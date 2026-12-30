//! Local CPU speed probe: how much does a *small* pair-grid student cost versus the
//! andes-class no-pair student and a deployed-class pair model? Weights are random
//! (untrained): forward latency is weight-independent, so this isolates architecture
//! cost. Run: `cargo run --release --example pair_speed_probe`.
use anyhow::Result;
use candle_core::Device;
use redeem_core::{PredictionInput, PredictionModel};
use redeem_foundation::distill::small_student_config;
use redeem_foundation::{Model, ModelConfig, PeptideBackbone, TargetNormalizationConfig};
use std::time::Instant;

fn no_pair_small() -> ModelConfig {
    // The andes-class student measured at ~0.29 ms/pep in exp0 (tiny) / 0.49 (small).
    small_student_config()
}

fn small_pair() -> ModelConfig {
    // Candidate: a minimal pair grid. Keep the pair width narrow and few layers, but a
    // modest model_dim so CCS/MS2 have the pair structure they need.
    let mut c = small_student_config();
    c.peptide_backbone = PeptideBackbone::ResiduePairTaskTokens;
    let p = &mut c.peptide;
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

fn deployed_pair() -> ModelConfig {
    // Deployed-class reference (l2p32s-ish): 2 transformer layers, pair_dim 32, model_dim 320,
    // specialists on (the real production heads). This is what we would be speeding up.
    let mut c = ModelConfig::default();
    c.peptide.transformer_layers = 2;
    c.peptide.pair_dim = Some(32);
    c.peptide.pair_ff_dim = Some(512);
    c.peptide.dropout = 0.0;
    c
}

fn research_pair() -> ModelConfig {
    // Full research default (model_dim 320, 8 transformer layers, pair_dim 128): the heavy
    // teacher-class upper bound.
    let mut c = ModelConfig::default();
    c.peptide.dropout = 0.0;
    c
}

fn build(config: ModelConfig) -> Result<Model> {
    let instruments = vec!["unknown".to_string(), "q exactive hf".to_string()];
    Ok(Model::new(
        config,
        TargetNormalizationConfig::default(),
        instruments,
        Device::Cpu,
    )?)
}

fn time_model(name: &str, config: ModelConfig, inputs: &[PredictionInput], reps: usize) -> Result<f64> {
    let model = build(config)?;
    // Warmup.
    for _ in 0..2 {
        model.predict_batch(inputs)?;
    }
    let start = Instant::now();
    for _ in 0..reps {
        model.predict_batch(inputs)?;
    }
    let elapsed = start.elapsed().as_secs_f64();
    let per_pep_ms = elapsed / (reps as f64 * inputs.len() as f64) * 1000.0;
    println!("{name:16} {per_pep_ms:8.3} ms/pep");
    Ok(per_pep_ms)
}

fn main() -> Result<()> {
    // A realistic tryptic-length cohort.
    let seqs = [
        "PEPTIDEK", "ACDEFGHIK", "LVNELTEFAK", "GLAGLGDVAEVR", "SAMPLERPEPTIDEK",
        "YLEFISDAIIHVLHSK", "VGAHAGEYGAEALER", "DLGEEHFK", "TVMENFVAFVDK", "EGVNDNEEGFFSAR",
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
    println!("batch={} peptides, CPU single-process\n", inputs.len());

    let np = time_model("no_pair_small", no_pair_small(), &inputs, 10)?;
    let sp = time_model("small_pair", small_pair(), &inputs, 6)?;
    let dp = time_model("deployed_pair", deployed_pair(), &inputs, 4)?;
    let rp = time_model("research_pair", research_pair(), &inputs, 3)?;

    println!("\n-- ratios --");
    println!("small_pair / no_pair     = {:.1}x slower than andes student", sp / np);
    println!("deployed_pair / small_pair = {:.1}x  (small-pair speedup vs deployed)", dp / sp);
    println!("research_pair / small_pair = {:.1}x  (small-pair speedup vs research teacher)", rp / sp);
    println!("research_pair / deployed_pair = {:.1}x", rp / dp);
    Ok(())
}
