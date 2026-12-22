use anyhow::{Context, Result};
use candle_core::Device;
use redeem_core::mass::ion_mobility_to_ccs_bruker;
use redeem_properties::{
    models::{
        ccs_cnn_tf_model::CCSCNNTFModel,
        model_interface::{ModelInterface, PredictionResult},
    },
    utils::data_handling::PeptideData,
};
use std::{path::PathBuf, sync::Arc};

struct PredictionContext {
    peptides: Vec<Arc<[u8]>>,
    mods: Vec<Arc<[u8]>>,
    mod_sites: Vec<Arc<[u8]>>,
    charges: Vec<i32>,
    observed_ccs: Vec<f32>,
}

impl PredictionContext {
    fn new(test_peptides: &[(&str, &str, &str, i32, f32)]) -> Self {
        let peptides = test_peptides
            .iter()
            .map(|(pep, _, _, _, _)| Arc::from(pep.as_bytes().to_vec().into_boxed_slice()))
            .collect();
        let mods = test_peptides
            .iter()
            .map(|(_, m, _, _, _)| Arc::from(m.as_bytes().to_vec().into_boxed_slice()))
            .collect();
        let mod_sites = test_peptides
            .iter()
            .map(|(_, _, s, _, _)| Arc::from(s.as_bytes().to_vec().into_boxed_slice()))
            .collect();
        let charges = test_peptides.iter().map(|(_, _, _, c, _)| *c).collect();
        let observed_ccs = test_peptides.iter().map(|(_, _, _, _, ccs)| *ccs).collect();

        Self {
            peptides,
            mods,
            mod_sites,
            charges,
            observed_ccs,
        }
    }
}

fn run_prediction(model: &mut CCSCNNTFModel, ctx: &PredictionContext) -> Result<()> {
    match model.predict(
        &ctx.peptides,
        &ctx.mods,
        &ctx.mod_sites,
        Some(ctx.charges.clone()),
        None,
        None,
    )? {
        PredictionResult::CCSResult(preds) => {
            let total_error: f32 = preds
                .iter()
                .zip(ctx.observed_ccs.iter())
                .map(|(pred, obs)| (pred - obs).abs())
                .sum();

            for ((pep, pred), obs) in ctx
                .peptides
                .iter()
                .zip(preds.clone())
                .zip(&ctx.observed_ccs)
            {
                println!(
                    "Peptide: {}, Predicted CCS: {:.6}, Observed CCS: {:.6}",
                    std::str::from_utf8(pep).unwrap_or(""),
                    pred,
                    obs
                );
            }

            println!(
                "Mean Absolute Error: {:.6}",
                total_error / preds.len() as f32
            );
        }
        _ => println!("Unexpected prediction result type."),
    }
    Ok(())
}

fn main() -> Result<()> {
    // Path to a redeem pretrained safetensors model (development: place under data/pretrained_models)
    let model_path = PathBuf::from(
        "data/pretrained_models/redeem/20251205_500_epochs_early_stopped_100_min_max_ccs_cnn_tf.safetensors",
    );
    // Redeem models currently ship without a sidecar constants yaml in the tree; pass None to use defaults
    let constants_path: Option<PathBuf> = None;
    let device = Device::new_cuda(0).unwrap_or(Device::Cpu);

    let mut model =
        CCSCNNTFModel::new(&model_path, constants_path.as_ref(), 0, 8, 4, true, device)?;

    let test_peptides = vec![
        (
            "SKEEETSIDVAGKP",
            "",
            "",
            2,
            ion_mobility_to_ccs_bruker(0.998, 2, 745.3727),
        ),
        (
            "LPILVPSAKKAIYM",
            "",
            "",
            2,
            ion_mobility_to_ccs_bruker(1.12, 2, 772.4677),
        ),
        (
            "RTPKIQVYSRHPAE",
            "",
            "",
            3,
            ion_mobility_to_ccs_bruker(0.838, 3, 561.3093),
        ),
        (
            "EEVQIDILDTAGQE",
            "",
            "",
            2,
            ion_mobility_to_ccs_bruker(1.02, 2, 780.3754),
        ),
        (
            "GAPLVKPLPVNPTDPA",
            "",
            "",
            2,
            ion_mobility_to_ccs_bruker(1.01, 2, 793.4511),
        ),
        (
            "FEDENFILK",
            "",
            "",
            2,
            ion_mobility_to_ccs_bruker(0.897, 2, 577.7901),
        ),
        (
            "YPSLPAQQV",
            "",
            "",
            1,
            ion_mobility_to_ccs_bruker(1.45, 1, 1002.5255),
        ),
        (
            "YLPPATQVV",
            "",
            "",
            2,
            ion_mobility_to_ccs_bruker(0.846, 2, 494.2792),
        ),
        (
            "YISPDQLADLYK",
            "",
            "",
            2,
            ion_mobility_to_ccs_bruker(0.979, 2, 713.3667),
        ),
        (
            "PSIVRLLQCDPSSAGQF",
            "",
            "",
            2,
            ion_mobility_to_ccs_bruker(1.10, 2, 909.4644),
        ),
    ];

    let ctx = PredictionContext::new(&test_peptides);
    run_prediction(&mut model, &ctx)
}
