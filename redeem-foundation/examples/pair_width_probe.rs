//! Quantify lever #1 (padding waste) end-to-end, now that the pair encoder is width-agnostic.
//! The residue-pair grid costs O((4+W)^2) per interaction block, but a typical tryptic peptide
//! is ~13 residues. `predict_batch` now crops the pair backbone to the batch's longest peptide
//! (numerically identical to padding to max_sequence_len; see the `pair_encoder_is_width_invariant`
//! distill test), so a single deployed width-64 model runs at batch width for free. This times
//! the SAME deployed config on a realistic short batch (auto-cropped) vs a full-width batch.
//! Forward latency is weight-independent, so random weights are fine.
//! Run: `cargo run --release --example pair_width_probe`.
use anyhow::Result;
use candle_core::Device;
use redeem_core::{PredictionInput, PredictionModel};
use redeem_foundation::distill::small_student_config;
use redeem_foundation::{Model, ModelConfig, PeptideBackbone, TargetNormalizationConfig};
use std::time::Instant;

fn small_pair(width: usize) -> ModelConfig {
    let mut c = small_student_config();
    c.peptide_backbone = PeptideBackbone::ResiduePairTaskTokens;
    let p = &mut c.peptide;
    p.max_sequence_len = width;
    p.model_dim = 160;
    p.num_attention_heads = 4;
    p.transformer_ff_dim = 320;
    p.transformer_layers = 2;
    p.graph_hidden_dim = 64;
    p.graph_layers = 2;
    p.pair_dim = Some(24);
    p.pair_ff_dim = Some(64);
    p.dropout = 0.0;
    c
}

fn no_pair(width: usize) -> ModelConfig {
    let mut c = small_student_config(); // ResidueTransformer, dim128, 3L (andes-class)
    c.peptide.max_sequence_len = width;
    c.peptide.dropout = 0.0;
    c
}

fn build(config: ModelConfig) -> Result<Model> {
    Ok(Model::new(
        config,
        TargetNormalizationConfig::default(),
        vec!["unknown".to_string(), "q exactive hf".to_string()],
        Device::Cpu,
    )?)
}

fn time_model(name: &str, config: ModelConfig, inputs: &[PredictionInput], reps: usize) -> Result<f64> {
    let model = build(config)?;
    for _ in 0..2 {
        model.predict_batch(inputs)?;
    }
    let start = Instant::now();
    for _ in 0..reps {
        model.predict_batch(inputs)?;
    }
    let per = start.elapsed().as_secs_f64() / (reps as f64 * inputs.len() as f64) * 1000.0;
    println!("{name:24} {per:8.3} ms/pep");
    Ok(per)
}

fn main() -> Result<()> {
    // Short tryptic peptides (all <= 16 residues): representative of real cohorts.
    let seqs = [
        "PEPTIDEK", "ACDEFGHIK", "LVNELTEFAK", "GLAGLGDVAEVR", "DLGEEHFK",
        "TVMENFVAFVDK", "EGVNDNEEGFFSAR", "YLEFISDAIIHVLHSK", "VGAHAGEYGAEALER", "SAMPLERPEPTIDEK",
    ];
    let make = |pool: &[&str], n: usize| -> Vec<PredictionInput> {
        (0..n)
            .map(|i| {
                let mut input = PredictionInput::unmodified(pool[i % pool.len()]);
                input.charge = Some(2 + (i % 3) as i32);
                input.precursor_mz = Some(500.0 + (i % 400) as f32);
                input.nce = Some(27.0);
                input.instrument_id = Some(1);
                input
            })
            .collect()
    };
    let short = make(&seqs, 64);
    // A 62-mer forces the batch to (near) full width 64: the pre-crop behavior.
    let long_seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYAC"; // 62 res
    let full = make(&[long_seq], 64);

    println!("deployed small_pair W=64, batch=64, CPU single-process\n");
    println!("-- same model, width-agnostic predict_batch auto-crops to batch-longest --");
    let fast = time_model("short batch (crops ~16)", small_pair(64), &short, 6)?;
    let slow = time_model("full-width batch (62)  ", small_pair(64), &full, 6)?;
    println!("    -> {:.2}x faster on the short (real) batch\n", slow / fast);

    println!("-- andes no-pair reference (O(W), not O(W^2)) --");
    let np = time_model("no_pair  short batch   ", no_pair(64), &short, 10)?;
    println!("\nsmall_pair(cropped) / no_pair = {:.1}x", fast / np);
    Ok(())
}
