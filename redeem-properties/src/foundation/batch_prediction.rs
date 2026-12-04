//! Versioned YAML boundary for subprocess callers. No transport dependencies.
use super::{runtime::prediction_record, FoundationModel, ObservedSpectrumPeak};
use crate::models::model_interface::{
    PredictionInput, PredictionModel, PredictionModification, PredictionModificationSite,
    PredictionOutput,
};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchPredictionRequest {
    pub schema_version: u32,
    pub rows: Vec<BatchPredictionRow>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchPredictionRow {
    pub id: String,
    pub sequence: String,
    #[serde(default)]
    pub modifications: Vec<BatchMassModification>,
    /// Precursor charge. May be omitted for RT-only rows when the property checkpoint sets
    /// `model.peptide.charge_invariant_rt`; such rows return `predicted_rt` only, and
    /// CCS/MS2/inverse scoring still require a charge.
    #[serde(default)]
    pub charge: Option<i32>,
    /// Precursor m/z. Required with `charge`, and must be omitted together with it.
    #[serde(default)]
    pub precursor_mz: Option<f32>,
    /// Observed RT in seconds, never used as a prediction label/input.
    pub rt: Option<f32>,
    pub peaks: Vec<BatchPeak>,
    pub nce: Option<f32>,
    pub instrument: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchMassModification {
    /// 1-based residue. 0 = N terminus, length+1 = C terminus.
    pub position: usize,
    pub mass_delta: f32,
    pub unimod_id: Option<u32>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchPeak {
    pub mz: f32,
    pub intensity: f32,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct BatchPredictionResponse {
    pub schema_version: u32,
    pub predicted_rt_units: String,
    pub inverse_score_semantics: String,
    pub rows: Vec<BatchPredictionResult>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct BatchPredictionResult {
    pub id: String,
    /// [`input_fingerprint`] of the model inputs this row was predicted from. Cached
    /// labels must match it before reuse (see `foundation_distill --labels`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_rt: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_ccs: Option<f32>,
    /// Native [cleavage][channel] intensities, including checkpoint padding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_ms2: Option<Vec<Vec<f32>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inverse_score: Option<f32>,
}

/// Versioned identity of the model inputs (peptidoform, charge, precursor m/z, NCE,
/// instrument). Observed RT and peaks are not model inputs and do not change it.
/// FNV-1a over the `Debug` form, so any change to `PredictionInput` invalidates caches.
pub fn input_fingerprint(input: &PredictionInput) -> String {
    let hash = format!("{input:?}")
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
    format!("v1:{hash:016x}")
}

impl BatchPredictionRow {
    fn input(&self) -> Result<PredictionInput> {
        ensure!(!self.id.trim().is_empty(), "id must not be empty");
        ensure!(
            !self.sequence.is_empty()
                && self
                    .sequence
                    .bytes()
                    .all(|a| b"ACDEFGHIKLMNPQRSTVWY".contains(&a)),
            "sequence must contain canonical uppercase amino acids"
        );
        ensure!(
            self.charge.map_or(true, |charge| charge > 0),
            "charge must be positive"
        );
        ensure!(
            self.precursor_mz
                .map_or(true, |mz| mz.is_finite() && mz > 0.),
            "precursor_mz must be positive and finite"
        );
        ensure!(
            self.charge.is_some() == self.precursor_mz.is_some(),
            "charge and precursor_mz must be given together (omit both for RT-only rows)"
        );
        ensure!(
            self.rt.map_or(true, |v| v.is_finite() && v >= 0.),
            "rt must be finite nonnegative seconds"
        );
        ensure!(
            self.nce.map_or(true, |v| v.is_finite() && v >= 0.),
            "nce must be finite and nonnegative"
        );
        ensure!(
            self.instrument
                .as_ref()
                .map_or(true, |v| !v.trim().is_empty()),
            "instrument must not be empty"
        );
        for p in &self.peaks {
            ensure!(
                p.mz.is_finite() && p.mz > 0. && p.intensity.is_finite() && p.intensity >= 0.,
                "peaks require positive finite mz and nonnegative finite intensity"
            );
        }
        let modifications = self
            .modifications
            .iter()
            .map(|m| {
                ensure!(
                    m.position <= self.sequence.len() + 1 && m.mass_delta.is_finite(),
                    "invalid modification position or mass_delta"
                );
                if let Some(definition) = m.unimod_id.and_then(super::common_unimod_definition) {
                    ensure!(
                        (m.mass_delta - definition.mass_delta).abs() <= 0.001,
                        "mass_delta disagrees with unimod_id {}",
                        definition.unimod_id
                    );
                }
                Ok(PredictionModification {
                    site: if m.position == 0 {
                        PredictionModificationSite::NTerm
                    } else if m.position == self.sequence.len() + 1 {
                        PredictionModificationSite::CTerm
                    } else {
                        PredictionModificationSite::Residue(m.position - 1)
                    },
                    mass_delta: m.mass_delta,
                    unimod_id: m.unimod_id,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(PredictionInput {
            sequence: self.sequence.clone(),
            modifications,
            charge: self.charge,
            precursor_mz: self.precursor_mz,
            nce: self.nce,
            instrument_id: None,
            instrument_name: self.instrument.clone(),
        })
    }
}

impl BatchPredictionRequest {
    /// Validated model inputs, one per row, in row order (used by distillation).
    pub fn prediction_inputs(&self) -> Result<Vec<PredictionInput>> {
        self.validate()?;
        self.rows.iter().map(BatchPredictionRow::input).collect()
    }

    /// Validate the complete request before loading models or running inference.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.schema_version == 1,
            "unsupported schema_version (expected 1)"
        );
        let mut ids = HashSet::new();
        for row in &self.rows {
            ensure!(ids.insert(&row.id), "duplicate row id: {}", row.id);
            row.input().with_context(|| format!("row {}", row.id))?;
        }
        Ok(())
    }

    /// Chunking bounds model tensor memory. Fail the whole request on any error.
    pub fn predict(
        &self,
        predictor: Option<&(dyn PredictionModel + Sync)>,
        inverse: Option<&FoundationModel>,
        batch_size: usize,
    ) -> Result<BatchPredictionResponse> {
        self.validate()?;
        ensure!(batch_size > 0, "batch_size must be positive");
        ensure!(
            predictor.is_some() || inverse.is_some(),
            "at least one prediction model is required"
        );
        let mut results = Vec::with_capacity(self.rows.len());
        let mut properties = match predictor {
            Some(model) => Some(self.predict_properties(model, batch_size)?.into_iter()),
            None => None,
        };
        for (row, input) in self
            .rows
            .iter()
            .zip(self.rows.iter().map(BatchPredictionRow::input))
        {
            let input = input?;
            let output = match properties.as_mut() {
                Some(p) => p.next().context("property prediction missing for row")?,
                None => Default::default(),
            };
            {
                let mut inverse_input = input.clone();
                if let (Some(model), Some(name)) = (inverse, row.instrument.as_deref()) {
                    inverse_input.instrument_id = model
                        .instrument_names()
                        .iter()
                        .position(|known| known.eq_ignore_ascii_case(name))
                        .map(|index| index as u32);
                }
                // Inverse scoring needs a precursor, so RT-only rows without charge skip it.
                let inverse_score = match inverse {
                    Some(model) if inverse_input.charge.is_some() => {
                        let mut record = prediction_record(&inverse_input)?;
                        record.observed_spectrum_peaks = row
                            .peaks
                            .iter()
                            .map(|p| ObservedSpectrumPeak {
                                mz: p.mz,
                                intensity: p.intensity,
                            })
                            .collect();
                        model
                            .inverse_mean_nll(&record)
                            .with_context(|| format!("inverse row {}", row.id))?
                    }
                    _ => None,
                };
                ensure!(
                    output.rt.map_or(true, f32::is_finite)
                        && output.ccs.map_or(true, f32::is_finite)
                        && inverse_score.map_or(true, f32::is_finite),
                    "nonfinite prediction for {}",
                    row.id
                );
                if let Some(ms2) = &output.ms2 {
                    ensure!(
                        ms2.len() >= input.sequence.len().saturating_sub(1)
                            && ms2.iter().all(|channels| channels.len() >= 4),
                        "invalid MS2 dimensions for {}",
                        row.id
                    );
                    ensure!(
                        ms2.iter().flatten().all(|x| x.is_finite() && *x >= 0.),
                        "invalid MS2 prediction for {}",
                        row.id
                    );
                }
                results.push(BatchPredictionResult {
                    id: row.id.clone(),
                    input_fingerprint: Some(input_fingerprint(&input)),
                    predicted_rt: output.rt,
                    predicted_ccs: output.ccs,
                    predicted_ms2: output.ms2,
                    inverse_score,
                });
            }
        }
        Ok(BatchPredictionResponse { schema_version: 1, predicted_rt_units: "checkpoint_native_not_necessarily_seconds".into(),
            inverse_score_semantics: "neural_teacher_forced_mean_token_negative_log_likelihood_including_EOS_lower_is_better_not_calibrated_probability_absent_without_inverse_checkpoint_or_positive_peaks".into(), rows: results })
    }

    /// Property predictions per row. Rows with identical model inputs (same peptidoform,
    /// charge, precursor m/z, NCE, instrument) are predicted once; property models do not
    /// read peaks or observed RT. Batches run on the rayon pool (`RAYON_NUM_THREADS`).
    fn predict_properties(
        &self,
        model: &(dyn PredictionModel + Sync),
        batch_size: usize,
    ) -> Result<Vec<PredictionOutput>> {
        use rayon::prelude::*;
        let inputs = self
            .rows
            .iter()
            .map(BatchPredictionRow::input)
            .collect::<Result<Vec<_>>>()?;
        let mut unique: Vec<&PredictionInput> = Vec::new();
        let mut slot = Vec::with_capacity(inputs.len());
        let mut seen: HashMap<String, usize> = HashMap::new();
        for input in &inputs {
            // ponytail: Debug string as the dedup key (f32 fields are not Hash).
            let key = format!("{input:?}");
            let next = unique.len();
            let i = *seen.entry(key).or_insert(next);
            if i == next {
                unique.push(input);
            }
            slot.push(i);
        }
        // Sort by length so each batch pads only to near-equal peptides (dynamic padding).
        let mut order: Vec<usize> = (0..unique.len()).collect();
        order.sort_by_key(|&i| unique[i].sequence.len());
        let chunks: Vec<Vec<usize>> = order.chunks(batch_size).map(<[usize]>::to_vec).collect();
        let mut outputs: Vec<Option<PredictionOutput>> = vec![None; unique.len()];
        let predicted = chunks
            .par_iter()
            .map(|chunk| {
                let inputs: Vec<PredictionInput> =
                    chunk.iter().map(|&i| unique[i].clone()).collect();
                let out = model.predict_batch(&inputs)?;
                ensure!(out.len() == chunk.len(), "predictor batch length mismatch");
                Ok(out)
            })
            .collect::<Result<Vec<_>>>()?;
        for (chunk, out) in chunks.iter().zip(predicted) {
            for (&i, o) in chunk.iter().zip(out) {
                outputs[i] = Some(o);
            }
        }
        Ok(slot
            .into_iter()
            .map(|i| outputs[i].clone().expect("every unique input predicted"))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foundation::{FoundationModelConfig, FoundationPeptideBackbone};
    use crate::models::model_interface::PredictionOutput;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const REQUEST: &str = "schema_version: 1\nrows:\n- id: psm-1\n  sequence: PEPTIDE\n  charge: 2\n  precursor_mz: 400.2\n  rt: 123.4\n  peaks: []\n  modifications: [{position: 0, mass_delta: 42.010565}, {position: 3, mass_delta: 15.994915}, {position: 8, mass_delta: -0.984}]\n";
    fn request() -> BatchPredictionRequest {
        serde_yaml::from_str(REQUEST).unwrap()
    }

    /// Counts predicted rows (not calls) so dedup is observable.
    struct Fake(AtomicUsize);
    impl PredictionModel for Fake {
        fn predict_batch(&self, inputs: &[PredictionInput]) -> Result<Vec<PredictionOutput>> {
            self.0.fetch_add(inputs.len(), Ordering::SeqCst);
            Ok(inputs
                .iter()
                .map(|i| PredictionOutput {
                    rt: Some(1.),
                    ccs: Some(200.),
                    ms2: Some(vec![vec![1.; 8]; i.sequence.len() - 1]),
                })
                .collect())
        }
    }

    #[test]
    fn strict_yaml_and_boundaries() {
        request().validate().unwrap();
        let mut mismatched = request();
        mismatched.rows[0].modifications[0].unimod_id = Some(35);
        assert!(mismatched.validate().is_err());
        for (from, to) in [
            ("schema_version: 1", "schema_version: 2"),
            ("charge: 2", "charge: 0"),
            ("charge: 2", "charge: -1"),
            ("  charge: 2\n", ""),
            ("  precursor_mz: 400.2\n", ""),
            ("PEPTIDE", "PEpTIDE"),
            ("400.2", ".nan"),
            ("400.2", "-1"),
            ("123.4", "-.inf"),
            ("position: 3", "position: 9"),
            ("15.994915", ".inf"),
            ("peaks: []", "peaks: [{mz: 1, intensity: -1}]"),
            ("peaks: []", "peaks: [{mz: 0, intensity: 1}]"),
            ("peaks: []", "peaks: [{mz: 1, intensity: .nan}]"),
            ("rt: 123.4", "nce: -1"),
            ("rt: 123.4", "instrument: ''"),
            ("id: psm-1", "id: ''"),
        ] {
            let value: BatchPredictionRequest =
                serde_yaml::from_str(&REQUEST.replace(from, to)).unwrap();
            assert!(value.validate().is_err(), "accepted {from} -> {to}");
        }
        assert!(serde_yaml::from_str::<BatchPredictionRequest>(
            &REQUEST.replace("charge:", "chrage:")
        )
        .is_err());
        let input = request().rows[0].input().unwrap();
        assert_eq!(
            input.modifications[0].site,
            PredictionModificationSite::NTerm
        );
        assert_eq!(
            input.modifications[1].site,
            PredictionModificationSite::Residue(2)
        );
        assert_eq!(
            input.modifications[2].site,
            PredictionModificationSite::CTerm
        );
    }

    #[test]
    fn batching_order_duplicates_empty_and_output_yaml() {
        let mut r = request();
        let fake = Fake(AtomicUsize::new(0));
        r.rows.push(request().rows.remove(0));
        assert!(r.predict(Some(&fake), None, 1).is_err());
        assert_eq!(fake.0.load(Ordering::SeqCst), 0);
        r.rows[1].id = "psm-2".into();
        // Same model inputs (peaks/RT differ only) are predicted once, results fanned out.
        r.rows[1].rt = Some(999.);
        let response = r.predict(Some(&fake), None, 1).unwrap();
        assert_eq!(fake.0.load(Ordering::SeqCst), 1);
        assert_eq!(response.rows[1].id, "psm-2");
        assert_eq!(response.rows[1].predicted_ccs, Some(200.));
        // Fingerprint tracks model inputs only: observed RT/peaks do not change it.
        assert_eq!(
            response.rows[0].input_fingerprint,
            response.rows[1].input_fingerprint
        );
        let fp = response.rows[0].input_fingerprint.clone().unwrap();
        assert!(fp.starts_with("v1:"));
        let mut changed = r.rows[0].input().unwrap();
        changed.sequence = "PEPTIDK".into();
        assert_ne!(input_fingerprint(&changed), fp);
        r.rows[1].charge = Some(3);
        r.predict(Some(&fake), None, 1).unwrap();
        assert_eq!(fake.0.load(Ordering::SeqCst), 3);
        let yaml = serde_yaml::to_string(&response).unwrap();
        let parsed: serde_yaml::Value = serde_yaml::from_str(&yaml).unwrap();
        assert!(parsed["rows"][0].get("inverse_score").is_none());
        assert!(parsed["rows"][0].get("predicted_ms2").is_some());
        assert_eq!(parsed["rows"][0]["predicted_ccs"].as_f64(), Some(200.));
        assert!(r.predict(Some(&fake), None, 0).is_err());
        r.rows.clear();
        assert!(r.predict(Some(&fake), None, 1).unwrap().rows.is_empty());
    }

    #[test]
    fn rejects_broken_model_output() {
        struct Broken(bool);
        impl PredictionModel for Broken {
            fn predict_batch(&self, _: &[PredictionInput]) -> Result<Vec<PredictionOutput>> {
                Ok(if self.0 {
                    vec![]
                } else {
                    vec![PredictionOutput {
                        rt: Some(f32::NAN),
                        ..Default::default()
                    }]
                })
            }
        }
        assert!(request().predict(Some(&Broken(true)), None, 1).is_err());
        assert!(request().predict(Some(&Broken(false)), None, 1).is_err());
        assert!(request().predict(None, None, 1).is_err());
    }

    #[test]
    fn rt_only_rows_may_omit_charge_and_precursor_mz() {
        const RT_ONLY: &str =
            "schema_version: 1\nrows:\n- id: rt-only\n  sequence: PEPTIDE\n  peaks: [{mz: 150, intensity: 100}]\n";
        let r: BatchPredictionRequest = serde_yaml::from_str(RT_ONLY).unwrap();
        r.validate().unwrap();
        let input = r.rows[0].input().unwrap();
        assert_eq!((input.charge, input.precursor_mz), (None, None));
        // m/z without a charge (or the reverse) is rejected.
        let with_mz: BatchPredictionRequest =
            serde_yaml::from_str(&RT_ONLY.replace("  peaks", "  precursor_mz: 400.2\n  peaks"))
                .unwrap();
        assert!(with_mz.validate().is_err());
        // Property models decide whether charge-less rows are allowed (only
        // charge-invariant RT checkpoints accept them); inverse scoring is skipped.
        let fake = Fake(AtomicUsize::new(0));
        let model = tiny_inverse_model();
        let response = r.predict(Some(&fake), Some(&model), 1).unwrap();
        assert_eq!(response.rows[0].predicted_rt, Some(1.));
        assert!(response.rows[0].inverse_score.is_none());
    }

    fn tiny_inverse_model() -> FoundationModel {
        // Random tiny weights test wiring only, not scientific checkpoint quality.
        let mut config = FoundationModelConfig::default();
        config.peptide_backbone = FoundationPeptideBackbone::ResidueTransformer;
        config.peptide.max_sequence_len = 12;
        config.peptide.graph_hidden_dim = 16;
        config.peptide.graph_layers = 1;
        config.peptide.model_dim = 16;
        config.peptide.num_attention_heads = 2;
        config.peptide.transformer_ff_dim = 32;
        config.peptide.transformer_layers = 1;
        config.peptide.dropout = 0.;
        config.inverse.max_tokens = 20;
        config.inverse.model_dim = 16;
        config.inverse.num_attention_heads = 2;
        config.inverse.feed_forward_dim = 32;
        config.inverse.spectrum_layers = 1;
        config.inverse.decoder_layers = 1;
        config.inverse.dropout = 0.;
        config.inverse.spectrum.max_peaks = 8;
        FoundationModel::new(config, Default::default(), vec![], candle_core::Device::Cpu).unwrap()
    }

    #[test]
    fn neural_inverse_uses_actual_model_nll() {
        let model = tiny_inverse_model();
        let mut r = request();
        r.rows[0].peaks = vec![BatchPeak {
            mz: 150.,
            intensity: 100.,
        }];
        let mut record = prediction_record(&r.rows[0].input().unwrap()).unwrap();
        record.observed_spectrum_peaks = vec![ObservedSpectrumPeak {
            mz: 150.,
            intensity: 100.,
        }];
        let expected = model.inverse_mean_nll(&record).unwrap().unwrap();
        let result = r.predict(None, Some(&model), 1).unwrap();
        assert!(result.rows[0].predicted_rt.is_none());
        assert!(result.rows[0].predicted_ccs.is_none());
        assert!(result.rows[0].predicted_ms2.is_none());
        assert!(expected.is_finite() && expected > 0.);
        assert!((result.rows[0].inverse_score.unwrap() - expected).abs() < 1e-5);
        r.rows[0].peaks.clear();
        assert!(r.predict(None, Some(&model), 1).unwrap().rows[0]
            .inverse_score
            .is_none());
        r.rows[0].peaks.push(BatchPeak {
            mz: 150.,
            intensity: 0.,
        });
        assert!(r.predict(None, Some(&model), 1).unwrap().rows[0]
            .inverse_score
            .is_none());
    }

    #[test]
    #[ignore = "set REDEEM_BATCH_PREDICT_BIN to a built foundation_batch_predict executable"]
    fn executable_file_and_stdio_protocol() -> Result<()> {
        use std::{
            fs,
            io::Write,
            process::{Command, Stdio},
        };
        let binary = std::env::var("REDEEM_BATCH_PREDICT_BIN")?;
        let root = std::env::temp_dir().join(format!(
            "redeem-batch-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&root)?;
        let outcome = (|| -> Result<()> {
            let model = tiny_inverse_model();
            let checkpoint = root.join("checkpoint");
            let metadata = crate::foundation::FoundationCheckpointMetadata::new(
                model.config().clone(),
                Default::default(),
                vec![],
            );
            model.save_checkpoint(&checkpoint, &metadata)?;
            let yaml = REQUEST.replace("peaks: []", "peaks: [{mz: 150, intensity: 100}]");
            let request = root.join("request.yaml");
            let response = root.join("response.yaml");
            fs::write(&request, &yaml)?;
            let run = || {
                Command::new(&binary)
                    .arg("--inverse-checkpoint")
                    .arg(&checkpoint)
                    .arg("--request")
                    .arg(&request)
                    .arg("--response")
                    .arg(&response)
                    .output()
            };
            let result = run()?;
            ensure!(
                result.status.success(),
                "CLI failed: {}",
                String::from_utf8_lossy(&result.stderr)
            );
            ensure!(result.stdout.is_empty(), "file mode polluted stdout");
            let value: serde_yaml::Value = serde_yaml::from_str(&fs::read_to_string(&response)?)?;
            ensure!(value["rows"][0]["id"].as_str() == Some("psm-1"), "ID lost");
            ensure!(
                value["rows"][0]["inverse_score"]
                    .as_f64()
                    .is_some_and(|v| v.is_finite() && v > 0.),
                "missing neural NLL"
            );
            ensure!(
                value["rows"][0].get("predicted_rt").is_none(),
                "inverse-only returned properties"
            );
            let existing = fs::read(&response)?;
            ensure!(!run()?.status.success(), "existing output overwritten");
            ensure!(
                fs::read(&response)? == existing,
                "existing response changed"
            );
            let mut child = Command::new(&binary)
                .arg("--inverse-checkpoint")
                .arg(&checkpoint)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()?;
            child.stdin.take().unwrap().write_all(yaml.as_bytes())?;
            let result = child.wait_with_output()?;
            ensure!(
                result.status.success(),
                "stdio mode failed: {}",
                String::from_utf8_lossy(&result.stderr)
            );
            let stdio: serde_yaml::Value = serde_yaml::from_slice(&result.stdout)?;
            ensure!(stdio == value, "file and stdio predictions differ");
            fs::write(&request, yaml.replace("charge: 2", "charge: 0"))?;
            let invalid = Command::new(&binary)
                .arg("--request")
                .arg(&request)
                .arg("--inverse-checkpoint")
                .arg(root.join("nonexistent"))
                .output()?;
            ensure!(
                !invalid.status.success() && invalid.stdout.is_empty(),
                "invalid input emitted success"
            );
            ensure!(
                String::from_utf8_lossy(&invalid.stderr).contains("charge must be positive"),
                "validation did not precede loading"
            );
            Ok(())
        })();
        fs::remove_dir_all(&root)?;
        outcome
    }
}
