//! Pretrained parity: outputs of the Python `predict` path must match the values
//! captured from the legacy RT/CCS/MS2 model wrappers at cfe7d75.
use candle_core::Device;
use redeem_peptdeep::models::property_model::{PropertyKind, PropertyModel};
use redeem_peptdeep::pretrained::{locate_pretrained_model, PretrainedModel};
use redeem_peptdeep::utils::data_handling::PeptideData;
use redeem_peptdeep::utils::peptdeep_utils::{
    get_modification_indices, get_modification_string, remove_mass_shift, MODIFICATION_MAP,
};
use std::path::PathBuf;
use std::str::FromStr;

mod fixtures {
    include!("fixtures/pretrained_parity.rs");
}

const PEPS: [&str; 3] = [
    "AGHC[+57.0215]EWQM[+15.9949]KYR",
    "QPYAVSELAGHQTSAESWGTGR",
    "GM[+15.9949]SVSDLADKLSTDDLNSLIAHAHR",
];
const CHARGES: [i32; 3] = [2, 2, 3];
const NCE: i32 = 20;

/// Mirrors `peptide_data` in redeem-properties-py.
fn peptides(charges: bool, ms2: bool) -> Vec<PeptideData> {
    PEPS.iter()
        .zip(CHARGES)
        .map(|(pep, charge)| {
            PeptideData::new(
                pep,
                &remove_mass_shift(pep),
                &get_modification_string(pep, &MODIFICATION_MAP),
                &get_modification_indices(pep),
                charges.then_some(charge),
                None,
                ms2.then_some(NCE),
                ms2.then_some("QE"),
                None,
                None,
                None,
                None,
            )
        })
        .collect()
}

/// Mirrors `from_pretrained` in redeem-properties-py (sidecar constants for CCS/MS2).
fn load(kind: PropertyKind, name: &str) -> PropertyModel {
    let pm = PretrainedModel::from_str(name).unwrap();
    let path = locate_pretrained_model(pm.clone()).unwrap();
    let sidecar = PathBuf::from(format!("{}.model_const.yaml", path.display()));
    let constants = (kind != PropertyKind::RT && sidecar.exists()).then_some(sidecar.as_path());
    PropertyModel::load(kind, &path, constants, pm.arch(), Device::Cpu).unwrap()
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!(
            (a - e).abs() <= 1e-5 * e.abs().max(1.0),
            "{actual:?} != {expected:?}"
        );
    }
}

#[test]
fn test_rt_pretrained_parity_fixture() {
    for (name, expected) in [
        ("rt", fixtures::RT_RT_CNN_TF),
        ("alphapeptdeep-rt", fixtures::RT_RT_CNN_LSTM),
    ] {
        let out = load(PropertyKind::RT, name)
            .predict_peptides(&peptides(false, false))
            .unwrap();
        let rt: Vec<f32> = out
            .iter()
            .map(|p| p.retention_time.unwrap_or_default())
            .collect();
        assert_close(&rt, &expected);
    }
}

#[test]
fn test_ccs_pretrained_parity_fixture() {
    for (name, expected) in [
        ("ccs", fixtures::CCS_CCS_CNN_TF),
        ("alphapeptdeep-ccs", fixtures::CCS_CCS_CNN_LSTM),
    ] {
        let out = load(PropertyKind::CCS, name)
            .predict_peptides(&peptides(true, false))
            .unwrap();
        let ccs: Vec<f32> = out.iter().map(|p| p.ccs.unwrap_or_default()).collect();
        assert_close(&ccs, &expected);
    }
}

/// An optional channel only some peptides carry (here NCE) stays out of every per-length
/// CNN-LSTM pass, as it stays out of a single padded batch.
#[test]
fn test_ccs_cnn_lstm_partial_metadata() {
    let mut peps = peptides(true, false);
    peps[1].nce = Some(30);
    let out = load(PropertyKind::CCS, "alphapeptdeep-ccs")
        .predict_peptides(&peps)
        .unwrap();
    let ccs: Vec<f32> = out.iter().map(|p| p.ccs.unwrap_or_default()).collect();
    assert_close(&ccs, &fixtures::CCS_CCS_CNN_LSTM);
    assert_eq!(out[1].nce, Some(30));
}

#[test]
fn test_ms2_pretrained_parity_fixture() {
    let out = load(PropertyKind::MS2, "ms2")
        .predict_peptides(&peptides(true, true))
        .unwrap();
    let expected: [&[[f32; 8]]; 3] = [&fixtures::MS2_0, &fixtures::MS2_1, &fixtures::MS2_2];
    assert_eq!(out.len(), 3);
    for (p, exp) in out.iter().zip(expected) {
        let m = p.ms2_intensities.clone().unwrap_or_default();
        assert_eq!((m.len(), m[0].len()), (exp.len(), 8));
        for (row, exp_row) in m.iter().zip(exp) {
            assert_close(row, exp_row);
        }
    }
}
