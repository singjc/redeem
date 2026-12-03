//! Emit candle expected RT/CCS/MS2 for the featurizer fixture cases.
//! Usage: foundation_fixture_expected <checkpoint_dir> <cases.tsv> <out_dir>
//! Writes per case `<out>/<case>/<tensor>` raw little-endian inputs (f32, u32 ids) plus
//! `rt_norm`, `ccs_norm`, `ms2` (normalized graph outputs) and `expected.tsv` (denormalized).
use anyhow::{bail, Context, Result};
use candle_core::Device;
use redeem_properties::foundation::slim::{
    FoundationFeaturizerConfig, FoundationModification, FoundationModificationSite,
    PeptideGraphFeaturizer, PeptidoformInput,
};
use redeem_properties::foundation::FoundationModel;
use std::{fmt::Write as _, fs, path::PathBuf};

fn parse_mod(e: &str) -> Result<FoundationModification> {
    let f: Vec<_> = e.split(':').collect();
    Ok(match f.as_slice() {
        ["N-term", "UniMod", id, m] => {
            FoundationModification::unimod(FoundationModificationSite::NTerm, 0, id.parse()?, m.parse()?)
        }
        [i, "UniMod", id, m] => FoundationModification::unimod(
            FoundationModificationSite::Residue(i.parse()?),
            i.parse()?,
            id.parse()?,
            m.parse()?,
        ),
        ["C-term", "mass", m] => {
            FoundationModification::mass_delta_at_site(FoundationModificationSite::CTerm, 0, m.parse()?)
        }
        [i, "mass", m] => FoundationModification::mass_delta(i.parse()?, m.parse()?),
        _ => bail!("invalid modification {e}"),
    })
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [ckpt, cases, out] = a.as_slice() else { bail!("usage: <checkpoint> <cases.tsv> <out>") };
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
        let mods = if f[2].is_empty() { vec![] } else { f[2].split(';').map(parse_mod).collect::<Result<_>>()? };
        let mut b = featurizer.featurize_data(&[PeptidoformInput { sequence: f[1].into(), modifications: mods }])?;
        b.charge[0] = f[3].parse()?;
        b.charge_present[0] = f[4].parse()?;
        b.precursor_mz[0] = f[5].parse()?;
        b.precursor_mz_present[0] = f[6].parse()?;
        b.nce[0] = f[7].parse()?;
        b.nce_present[0] = f[8].parse()?;
        b.instrument_ids[0] = f[9].parse()?;
        b.instrument_present[0] = f[10].parse()?;
        let (rt, ccs, preds) = model.predict_tensor_batch(&b).context(f[0].to_owned())?;
        let dir = PathBuf::from(out).join(f[0]);
        fs::create_dir_all(&dir)?;
        for (name, v) in [
            ("atom_features", &b.atom_features), ("adjacency", &b.adjacency), ("atom_mask", &b.atom_mask),
            ("residue_mask", &b.residue_mask), ("charge", &b.charge), ("charge_present", &b.charge_present),
            ("precursor_mz", &b.precursor_mz), ("precursor_mz_present", &b.precursor_mz_present),
            ("nce", &b.nce), ("nce_present", &b.nce_present), ("instrument_present", &b.instrument_present),
        ] {
            fs::write(dir.join(name), f32s(v))?;
        }
        for (name, v) in [("residue_ids", &b.residue_ids), ("instrument_ids", &b.instrument_ids)] {
            fs::write(dir.join(name), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        let p = &preds[0];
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
            f[0], p.rt.unwrap(), p.ccs.unwrap(), rt[0], ccs[0], ms2.len(), ms2[0].len()
        )?;
    }
    fs::write(PathBuf::from(out).join("expected.tsv"), &summary)?;
    print!("{summary}");
    Ok(())
}
