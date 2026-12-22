use anyhow::{Context, Result};
use csv::ReaderBuilder;
use redeem_io::headers::find_header;
use redeem_io::library::{
    has_ms2_transition_columns, parse_ms2_matrix, read_ms2_transition_records,
};
use redeem_properties::utils::peptdeep_utils::{
    ModificationMap, get_modification_indices, get_modification_string,
};
use redeem_properties::utils::{
    data_handling::{PeptideData, TargetNormalization},
    peptdeep_utils::remove_mass_shift,
};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::{collections::HashMap, sync::Arc};

fn record_field<'a>(
    record: &'a csv::StringRecord,
    headers: &csv::StringRecord,
    aliases: &[&str],
) -> Option<&'a str> {
    find_header(headers, aliases).and_then(|idx| record.get(idx))
}

fn arc_bytes(s: &str) -> Arc<[u8]> {
    Arc::from(s.as_bytes().to_vec().into_boxed_slice())
}

fn normalize_field_for_model(model_arch: &str) -> &'static str {
    if model_arch == "ms2_bert" {
        "ms2_intensities"
    } else if model_arch.contains("ccs") {
        "ccs"
    } else {
        "retention time"
    }
}

fn collect_target_values(peptides: &[PeptideData], normalize_field: &str) -> Vec<f32> {
    match normalize_field {
        "ccs" => peptides.iter().filter_map(|p| p.ccs).collect(),
        "ms2_intensities" => peptides
            .iter()
            .filter_map(|p| p.ms2_intensities.as_ref())
            .flat_map(|m| m.iter().flat_map(|row| row.iter().copied()))
            .filter(|v| v.is_finite())
            .collect(),
        _ => peptides.iter().filter_map(|p| p.retention_time).collect(),
    }
}

fn normalize_value(value: f32, norm: TargetNormalization) -> f32 {
    match norm {
        TargetNormalization::ZScore(mean, std) if std != 0.0 => (value - mean) / std,
        TargetNormalization::MinMax(min, max) if max != min => (value - min) / (max - min),
        TargetNormalization::ZScore(_, _) | TargetNormalization::MinMax(_, _) => 0.0,
        TargetNormalization::None => value,
    }
}

fn apply_normalization(
    peptides: &mut [PeptideData],
    normalize_field: &str,
    norm: TargetNormalization,
) {
    match normalize_field {
        "ccs" => {
            for peptide in peptides {
                if let Some(value) = peptide.ccs.as_mut() {
                    *value = normalize_value(*value, norm);
                }
            }
        }
        "ms2_intensities" => {
            for peptide in peptides {
                if let Some(intensities) = peptide.ms2_intensities.as_mut() {
                    for row in intensities {
                        for value in row {
                            *value = normalize_value(*value, norm);
                        }
                    }
                }
            }
        }
        _ => {
            for peptide in peptides {
                if let Some(value) = peptide.retention_time.as_mut() {
                    *value = normalize_value(*value, norm);
                }
            }
        }
    }
}

fn finalize_peptide_data(
    mut peptides: Vec<PeptideData>,
    model_arch: &str,
    normalize_target: Option<String>,
    norm_override: Option<TargetNormalization>,
    should_apply_normalization: bool,
) -> Result<(Vec<PeptideData>, TargetNormalization)> {
    let normalize_field = normalize_field_for_model(model_arch);

    if let Some(norm) = norm_override {
        if should_apply_normalization {
            apply_normalization(&mut peptides, normalize_field, norm);
        }
        return Ok((peptides, norm));
    }

    let target_values = collect_target_values(&peptides, normalize_field);
    let norm = match TargetNormalization::from_str(normalize_target) {
        TargetNormalization::ZScore(_, _) if !target_values.is_empty() => {
            let mean = target_values.iter().copied().sum::<f32>() / target_values.len() as f32;
            let std = (target_values
                .iter()
                .map(|v| (v - mean).powi(2))
                .sum::<f32>()
                / target_values.len() as f32)
                .sqrt();
            TargetNormalization::ZScore(mean, if std == 0.0 { 1.0 } else { std })
        }
        TargetNormalization::MinMax(_, _) if !target_values.is_empty() => {
            let min = target_values.iter().copied().fold(f32::INFINITY, f32::min);
            let max = target_values
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            TargetNormalization::MinMax(min, max)
        }
        _ => TargetNormalization::None,
    };

    if should_apply_normalization {
        apply_normalization(&mut peptides, normalize_field, norm);
    }

    Ok((peptides, norm))
}

/// Load peptide training data from a CSV or TSV file and optionally normalize RT.
///
/// Returns both the peptide vector and optionally (mean, std) of retention times.
pub fn load_peptide_data<P: AsRef<Path>>(
    path: P,
    model_arch: &str,
    nce: Option<i32>,
    instrument: Option<String>,
    normalize_target: Option<String>,
    norm_override: Option<TargetNormalization>,
    apply_normalization: bool,
    modifications: &HashMap<(String, Option<char>), ModificationMap>,
) -> Result<(Vec<PeptideData>, TargetNormalization)> {
    let file =
        File::open(&path).with_context(|| format!("Failed to open file: {:?}", path.as_ref()))?;
    let reader = BufReader::new(file);

    let is_tsv = path
        .as_ref()
        .extension()
        .map(|e| e == "tsv")
        .unwrap_or(false);
    let delimiter = if is_tsv { b'\t' } else { b',' };

    let mut rdr = ReaderBuilder::new()
        .delimiter(delimiter)
        .has_headers(true)
        .from_reader(reader);

    let headers = rdr.headers()?.clone();
    let mut peptides = Vec::new();

    if model_arch == "ms2_bert" && has_ms2_transition_columns(&headers) {
        let rows = read_ms2_transition_records(&mut rdr, &headers, nce, instrument)?;
        let peptides = rows
            .into_iter()
            .map(|row| {
                let naked = remove_mass_shift(&row.modified_sequence);
                let peptide_len = naked.len();
                PeptideData {
                    modified_sequence: arc_bytes(&row.modified_sequence),
                    naked_sequence: arc_bytes(&naked),
                    mods: arc_bytes(&get_modification_string(
                        &row.modified_sequence,
                        modifications,
                    )),
                    mod_sites: arc_bytes(&get_modification_indices(&row.modified_sequence)),
                    charge: Some(row.charge),
                    precursor_mass: row.precursor_mass,
                    nce: row.nce,
                    instrument: row.instrument.as_deref().map(arc_bytes),
                    retention_time: row.retention_time,
                    ion_mobility: row.ion_mobility,
                    ccs: row.ccs,
                    ms2_intensities: Some(if row.ms2.is_empty() {
                        vec![vec![0.0; 8]; peptide_len.saturating_sub(1)]
                    } else {
                        row.ms2
                    }),
                }
            })
            .collect::<Vec<_>>();
        return finalize_peptide_data(
            peptides,
            model_arch,
            normalize_target,
            norm_override,
            apply_normalization,
        );
    }

    for result in rdr.records() {
        let record = result?;

        let sequence_bytes: Arc<[u8]> = Arc::from(
            record
                .get(
                    find_header(
                        &headers,
                        &[
                            "sequence",
                            "naked_sequence",
                            "modified_sequence",
                            "peptide",
                            "peptide_sequence",
                        ],
                    )
                    .unwrap_or(2),
                )
                .unwrap_or("")
                .as_bytes()
                .to_vec()
                .into_boxed_slice(),
        );

        let sequence_str = String::from_utf8_lossy(&sequence_bytes);

        let naked_sequence = Arc::from(
            remove_mass_shift(&sequence_str)
                .as_bytes()
                .to_vec()
                .into_boxed_slice(),
        );
        let mods: Arc<[u8]> = Arc::from(
            get_modification_string(&sequence_str, modifications)
                .into_bytes()
                .into_boxed_slice(),
        );
        let mod_sites: Arc<[u8]> = Arc::from(
            get_modification_indices(&sequence_str)
                .into_bytes()
                .into_boxed_slice(),
        );

        let retention_time = record
            .get(find_header(&headers, &["retention time", "retention_time", "rt"]).unwrap_or(3))
            .and_then(|s| s.parse::<f32>().ok());

        let charge = match model_arch {
            "rt_cnn_lstm" | "rt_cnn_tf" => None,
            _ => record_field(
                &record,
                &headers,
                &[
                    "precursorcharge",
                    "precursor_charge",
                    "precursor charge",
                    "charge",
                ],
            )
            .and_then(|s| s.parse::<i32>().ok()),
        };

        let precursor_mass = record_field(
            &record,
            &headers,
            &[
                "precursor_mass",
                "precursor mass",
                "precursormz",
                "precursor_mz",
                "precursor mz",
            ],
        )
        .and_then(|s| s.parse::<f32>().ok());

        let ion_mobility = record_field(&record, &headers, &["ion_mobility", "ion mobility", "im"])
            .and_then(|s| s.parse::<f32>().ok());

        let ccs = record_field(&record, &headers, &["ccs"]).and_then(|s| s.parse::<f32>().ok());

        let ms2_intensities = if model_arch == "ms2_bert" {
            record_field(
                &record,
                &headers,
                &[
                    "ms2_intensities",
                    "ms2 intensities",
                    "fragment_intensities",
                    "fragment intensities",
                    "intensities",
                ],
            )
            .and_then(parse_ms2_matrix)
        } else {
            None
        };

        let in_nce = match model_arch {
            "ms2_bert" => nce.or_else(|| {
                record_field(&record, &headers, &["collisionenergy", "nce"])
                    .and_then(|s| s.parse::<i32>().ok())
            }),
            _ => None,
        };

        let in_instrument = match model_arch {
            "ms2_bert" => instrument
                .as_ref()
                .map(|s| Arc::from(s.as_bytes().to_vec().into_boxed_slice()))
                .or_else(|| {
                    record_field(&record, &headers, &["instrument"])
                        .map(|s| Arc::from(s.as_bytes().to_vec().into_boxed_slice()))
                }),
            _ => None,
        };

        peptides.push(PeptideData {
            modified_sequence: sequence_bytes,
            naked_sequence,
            mods,
            mod_sites,
            charge,
            precursor_mass,
            nce: in_nce,
            instrument: in_instrument,
            retention_time,
            ion_mobility,
            ccs,
            ms2_intensities,
        });
    }

    finalize_peptide_data(
        peptides,
        model_arch,
        normalize_target,
        norm_override,
        apply_normalization,
    )
}
