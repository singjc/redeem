//! Quantify lever #1 (padding waste): the residue-pair grid costs O((4+max_sequence_len)^2)
//! per interaction block, but a typical tryptic peptide is ~13 residues. This times the
//! small_pair forward at several max_sequence_len values on a fixed short-peptide batch.
//! Forward latency is weight-independent, so random weights are fine. The speedup from
//! width 64 -> ~16 is the accuracy-neutral payoff of making the pair encoder width-agnostic
//! (crop/bucket by peptide length) instead of always padding to 64.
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
    // Short tryptic peptides (all <= 16 residues): representative of real cohorts, so none
    // are truncated even at width 16.
    let seqs = [
        "PEPTIDEK", "ACDEFGHIK", "LVNELTEFAK", "GLAGLGDVAEVR", "DLGEEHFK",
        "TVMENFVAFVDK", "EGVNDNEEGFFSAR", "YLEFISDAIIHVLHSK", "VGAHAGEYGAEALER", "SAMPLERPEPTIDEK",
    ];
    let inputs: Vec<PredictionInput> = (0..64)
        .map(|i| {
            let mut input = PredictionInput::unmodified(seqs[i % seqs.len()]);
            input.charge = Some(2 + (i % 3) as i32);
            input.precursor_mz = Some(500.0 + (i % 400) as f32);
            input.nce = Some(27.0);
            input.instrument_id = Some(1);
            input
        })
        .collect();
    println!("batch={} short peptides (<=16 res), CPU single-process\n", inputs.len());

    println!("-- small_pair at varying max_sequence_len (pair grid is O((4+W)^2)) --");
    let mut base64 = 0.0;
    for w in [64usize, 48, 32, 24, 16] {
        let t = time_model(&format!("small_pair  W={w:<3}"), small_pair(w), &inputs, 6)?;
        if w == 64 {
            base64 = t;
        } else {
            println!("    -> {:.2}x faster than W=64", base64 / t);
        }
    }
    println!("\n-- andes no-pair reference (O(W), not O(W^2)) --");
    let np = time_model("no_pair     W=64 ", no_pair(64), &inputs, 10)?;
    println!("\nsmall_pair W=64 / no_pair W=64 = {:.1}x", base64 / np);
    Ok(())
}
