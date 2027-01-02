//! Speed-upside probe for architectural pair-compute reduction. Forward latency is
//! weight-independent, so this measures (with random weights) how much faster the small_pair
//! student runs with fewer interaction layers and/or smaller pair_dim -- the only remaining
//! speed lever after width-crop (shipped), rayon batch (maxed), and int8 (rejected, 50x slower).
//! It quantifies ONLY the speed gain; whether CCS survives each shrink needs a distill run.
//! Run: `cargo run --release --example pair_arch_probe`.
use anyhow::Result;
use candle_core::Device;
use redeem_core::{PredictionInput, PredictionModel};
use redeem_foundation::distill::small_student_config;
use redeem_foundation::{Model, ModelConfig, PeptideBackbone, TargetNormalizationConfig};
use std::time::Instant;

fn cfg(layers: usize, pair_dim: usize) -> ModelConfig {
    let mut c = small_student_config();
    c.peptide_backbone = PeptideBackbone::ResiduePairTaskTokens;
    let p = &mut c.peptide;
    p.max_sequence_len = 64;
    p.model_dim = 160;
    p.num_attention_heads = 4;
    p.transformer_ff_dim = 320;
    p.transformer_layers = layers;
    p.graph_hidden_dim = 64;
    p.graph_layers = 2;
    p.pair_dim = Some(pair_dim);
    p.pair_ff_dim = Some(pair_dim * 2 + 16);
    p.dropout = 0.0;
    c
}

fn time(name: &str, config: ModelConfig, inputs: &[PredictionInput], reps: usize, base: f64) -> Result<f64> {
    let model = Model::new(
        config,
        TargetNormalizationConfig::default(),
        vec!["unknown".to_string(), "q exactive hf".to_string()],
        Device::Cpu,
    )?;
    for _ in 0..2 {
        model.predict_batch(inputs)?;
    }
    let start = Instant::now();
    for _ in 0..reps {
        model.predict_batch(inputs)?;
    }
    let per = start.elapsed().as_secs_f64() / (reps as f64 * inputs.len() as f64) * 1000.0;
    let rel = if base > 0.0 { format!("{:.2}x", base / per) } else { "baseline".into() };
    println!("{name:28} {per:8.3} ms/pep   {rel:>10}");
    Ok(per)
}

fn main() -> Result<()> {
    // Short tryptic peptides (crop active); single process, single batch.
    let seqs = ["PEPTIDEK","ACDEFGHIK","LVNELTEFAK","GLAGLGDVAEVR","TVMENFVAFVDK","EGVNDNEEGFFSAR","YLEFISDAIIHVLHSK","SAMPLERPEPTIDEK"];
    let inputs: Vec<PredictionInput> = (0..64)
        .map(|i| {
            let mut x = PredictionInput::unmodified(seqs[i % seqs.len()]);
            x.charge = Some(2 + (i % 3) as i32);
            x.precursor_mz = Some(500.0 + (i % 400) as f32);
            x.nce = Some(27.0);
            x.instrument_id = Some(1);
            x
        })
        .collect();
    println!("batch={} short peptides, single process (speed only; CCS needs a distill run)\n", inputs.len());
    println!("{:28} {:>12}   {:>10}", "config", "ms/pep", "vs base");
    let base = time("baseline L=2 pair_dim=24", cfg(2, 24), &inputs, 6, 0.0)?;
    time("L=1 pair_dim=24", cfg(1, 24), &inputs, 6, base)?;
    time("L=2 pair_dim=16", cfg(2, 16), &inputs, 6, base)?;
    time("L=1 pair_dim=16", cfg(1, 16), &inputs, 6, base)?;
    time("L=1 pair_dim=12", cfg(1, 12), &inputs, 6, base)?;
    Ok(())
}
