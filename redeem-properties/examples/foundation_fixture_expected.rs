//! Emit candle expected RT/CCS/MS2 for the featurizer fixture cases.
//! Usage: foundation_fixture_expected <checkpoint_dir> <cases.tsv> <out_dir>
//! Writes per case `<out>/<case>/<tensor>` raw little-endian inputs (f32, u32 ids) plus
//! `rt_norm`, `ccs_norm`, `ms2` (normalized graph outputs) and `expected.tsv` (denormalized).
use anyhow::{bail, ensure, Context, Result};
use candle_core::Device;
use redeem_properties::foundation::slim::{
    FoundationFeaturizerConfig, FoundationModification, FoundationModificationSite,
    PeptideGraphFeaturizer, PeptidoformInput, PrecursorContext,
};
use redeem_properties::foundation::{self as rf, FoundationModel, FoundationTrainingRecord};
use redeem_properties::foundation::{
    FoundationModification as LocalMod, FoundationModificationSite as LocalSite,
};
use std::{fmt::Write as _, fs, path::PathBuf};

macro_rules! parse_mod {
    ($m:ident, $site:ident, $e:expr) => {{
        let e: &str = $e;
        let f: Vec<_> = e.split(':').collect();
        Ok::<_, anyhow::Error>(match f.as_slice() {
            ["N-term", "UniMod", id, m] => $m::unimod($site::NTerm, 0, id.parse()?, m.parse()?),
            [i, "UniMod", id, m] => $m::unimod(
                $site::Residue(i.parse()?),
                i.parse()?,
                id.parse()?,
                m.parse()?,
            ),
            ["C-term", "mass", m] => $m::mass_delta_at_site($site::CTerm, 0, m.parse()?),
            [i, "mass", m] => $m::mass_delta(i.parse()?, m.parse()?),
            _ => bail!("invalid modification {e}"),
        })
    }};
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [ckpt, cases, out] = a.as_slice() else {
        bail!("usage: <checkpoint> <cases.tsv> <out>")
    };
    let model = FoundationModel::load(ckpt, Device::Cpu)?;
    let featurizer = PeptideGraphFeaturizer::new(FoundationFeaturizerConfig {
        max_sequence_len: 64,
        max_atoms_per_residue: 24,
        atom_feature_dim: 12,
    })?;
    let text = fs::read_to_string(cases)?;
    let mut summary = String::from("case_id\trt\tccs\trt_norm\tccs_norm\tms2_shape\n");
    for row in text.lines().skip(1).filter(|r| !r.is_empty()) {
        let f: Vec<_> = row.split('\t').collect();
        let split = || f[2].split(';').filter(|x| !x.is_empty());
        let mods = split()
            .map(|e| parse_mod!(FoundationModification, FoundationModificationSite, e))
            .collect::<Result<Vec<_>>>()?;
        let mut b = featurizer.featurize_data(&[PeptidoformInput {
            sequence: f[1].into(),
            modifications: mods,
        }])?;
        let opt = |i: usize| -> Result<Option<f32>> {
            Ok((f[i + 1].parse::<f32>()? != 0.0).then_some(f[i].parse()?))
        };
        let context = PrecursorContext {
            charge: opt(3)?.map(|x| x as i32),
            precursor_mz: opt(5)?,
            nce: opt(7)?,
            instrument_id: (f[10].parse::<f32>()? != 0.0).then_some(f[9].parse()?),
        };
        b.set_context(&[context.clone()])?;
        // The fixture row must encode exactly what set_context produces.
        for (i, got) in [
            (3, b.charge[0]),
            (4, b.charge_present[0]),
            (5, b.precursor_mz[0]),
            (6, b.precursor_mz_present[0]),
            (7, b.nce[0]),
            (8, b.nce_present[0]),
            (9, b.instrument_ids[0] as f32),
            (10, b.instrument_present[0]),
        ] {
            ensure!(
                f[i].parse::<f32>()? == got,
                "{}: fixture column {i} != set_context",
                f[0]
            );
        }
        // Native inference resolves the caller's instrument id through the structured context's
        // inference alias and re-encodes it (an alias of 0 runs as unknown). The ONNX graph does
        // the same internally, so the saved inputs keep the caller's id while the native paths
        // below take the resolved context.
        let resolved_id = context.instrument_id.map(|id| {
            model
                .config()
                .peptide
                .instrument_context
                .as_ref()
                .map_or(id, |spec| spec.inference_id(id))
        });
        let resolved = PrecursorContext {
            instrument_id: resolved_id.filter(|&id| id != 0),
            ..context.clone()
        };
        let mut rb = featurizer.featurize_data(&[PeptidoformInput {
            sequence: f[1].into(),
            modifications: split()
                .map(|e| parse_mod!(FoundationModification, FoundationModificationSite, e))
                .collect::<Result<Vec<_>>>()?,
        }])?;
        rb.set_context(&[resolved.clone()])?;
        let record = FoundationTrainingRecord {
            peptidoform: rf::PeptidoformInput {
                sequence: f[1].into(),
                modifications: split()
                    .map(|e| parse_mod!(LocalMod, LocalSite, e))
                    .collect::<Result<Vec<_>>>()?,
            },
            retention_time: Default::default(),
            ccs: None,
            fragments: vec![],
            observed_spectrum_peaks: vec![],
            context: rf::TrainingContext {
                charge: context.charge,
                precursor_mz: context.precursor_mz,
                nce: context.nce,
                instrument_id: resolved.instrument_id,
                ..Default::default()
            },
            run_id: None,
        };
        let via_records = model.predict_records(&[record])?;
        let (rt, ccs, preds) = model.predict_tensor_batch(&rb).context(f[0].to_owned())?;
        let dir = PathBuf::from(out).join(f[0]);
        fs::create_dir_all(&dir)?;
        for (name, v) in [
            ("atom_features", &b.atom_features),
            ("adjacency", &b.adjacency),
            ("atom_mask", &b.atom_mask),
            ("residue_mask", &b.residue_mask),
            ("charge", &b.charge),
            ("charge_present", &b.charge_present),
            ("precursor_mz", &b.precursor_mz),
            ("precursor_mz_present", &b.precursor_mz_present),
            ("nce", &b.nce),
            ("nce_present", &b.nce_present),
            ("instrument_present", &b.instrument_present),
        ] {
            fs::write(dir.join(name), f32s(v))?;
        }
        for (name, v) in [
            ("residue_ids", &b.residue_ids),
            ("instrument_ids", &b.instrument_ids),
        ] {
            fs::write(
                dir.join(name),
                v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
            )?;
        }
        let p = &preds[0];
        let r = &via_records[0];
        ensure!(
            r.rt == p.rt && r.ccs == p.ccs && r.ms2 == p.ms2,
            "{}: record path != tensor path",
            f[0]
        );
        let ms2 = p.ms2.as_ref().unwrap();
        let flat: Vec<f32> = ms2.iter().flatten().copied().collect();
        fs::write(dir.join("rt_norm"), f32s(&rt))?;
        fs::write(dir.join("ccs_norm"), f32s(&ccs))?;
        fs::write(dir.join("ms2"), f32s(&flat))?;
        let mut tsv = String::from("cleavage\tchannel\tintensity\n");
        for (i, r) in ms2.iter().enumerate() {
            for (j, x) in r.iter().enumerate() {
                writeln!(tsv, "{i}\t{j}\t{x:e}")?;
            }
        }
        fs::write(dir.join("ms2.tsv"), tsv)?;
        writeln!(
            summary,
            "{}\t{:e}\t{:e}\t{:e}\t{:e}\t{}x{}",
            f[0],
            p.rt.unwrap(),
            p.ccs.unwrap(),
            rt[0],
            ccs[0],
            ms2.len(),
            ms2[0].len()
        )?;
    }
    fs::write(PathBuf::from(out).join("expected.tsv"), &summary)?;
    print!("{summary}");
    Ok(())
}
