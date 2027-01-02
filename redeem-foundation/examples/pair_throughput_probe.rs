//! Batch-throughput probe for the deployed small_pair student: the target workload is an
//! in-silico FASTA digest (a large set of peptides predicted at once), so the lever is
//! data-parallelism across peptides, not per-call latency. The production batch path
//! (`BatchPrediction::predict_properties`) already dedups, length-sorts for tight padding,
//! and runs chunks on the rayon pool; this probe replicates that and sweeps the thread count
//! to measure how throughput scales (and whether candle's matmul pool contends).
//!
//! Weights are random (forward latency is weight-independent). The width-agnostic crop is
//! active through `predict_batch`, so length-sorted chunks crop to near-peptide width.
//! Run: `cargo run --release --example pair_throughput_probe`.
use anyhow::Result;
use candle_core::Device;
use rayon::prelude::*;
use redeem_core::{PredictionInput, PredictionModel};
use redeem_foundation::distill::small_student_config;
use redeem_foundation::{Model, ModelConfig, PeptideBackbone, TargetNormalizationConfig};
use std::time::Instant;

fn small_pair() -> ModelConfig {
    let mut c = small_student_config();
    c.peptide_backbone = PeptideBackbone::ResiduePairTaskTokens;
    let p = &mut c.peptide;
    p.max_sequence_len = 64;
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

/// Deterministic pseudo-tryptic peptides: random length in [6, 30], ending in K/R.
fn digest(n: usize) -> Vec<PredictionInput> {
    const AA: &[u8] = b"ACDEFGHIKLMNPQRSTVWY";
    let mut state: u64 = 0x9e3779b97f4a7c15;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    (0..n)
        .map(|i| {
            let len = 6 + (next() % 25) as usize; // 6..=30
            let mut seq = String::with_capacity(len);
            for _ in 0..len - 1 {
                seq.push(AA[(next() % 20) as usize] as char);
            }
            seq.push(if next() % 2 == 0 { 'K' } else { 'R' });
            let mut input = PredictionInput::unmodified(&seq);
            input.charge = Some(2 + (i % 3) as i32);
            input.precursor_mz = Some(500.0 + (i % 600) as f32);
            input.nce = Some(27.0);
            input.instrument_id = Some(1);
            input
        })
        .collect()
}

fn length_sorted_chunks(inputs: &[PredictionInput], batch: usize) -> Vec<Vec<PredictionInput>> {
    let mut order: Vec<usize> = (0..inputs.len()).collect();
    order.sort_by_key(|&i| inputs[i].sequence.len());
    order
        .chunks(batch)
        .map(|c| c.iter().map(|&i| inputs[i].clone()).collect())
        .collect()
}

/// Nested rayon: chunk-parallel on an N-thread pool; candle matmul re-enters that same pool.
fn throughput_rayon(model: &Model, chunks: &[Vec<PredictionInput>], total: usize, threads: usize) -> Result<f64> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
    let start = Instant::now();
    pool.install(|| {
        chunks
            .par_iter()
            .map(|c| model.predict_batch(c).map(|o| o.len()))
            .collect::<Result<Vec<_>>>()
    })?;
    Ok(total as f64 / start.elapsed().as_secs_f64())
}

/// intra-op=1 x inter-op=K: global rayon pinned to 1 (serial matmul), chunks sharded across
/// K OS threads. Avoids the nested-pool contention.
fn throughput_osthreads(model: &Model, chunks: &[Vec<PredictionInput>], total: usize, threads: usize) -> Result<f64> {
    let start = Instant::now();
    let shards: Vec<&[Vec<PredictionInput>]> = {
        let per = chunks.len().div_ceil(threads);
        chunks.chunks(per.max(1)).collect()
    };
    std::thread::scope(|s| {
        let handles: Vec<_> = shards
            .iter()
            .map(|shard| {
                s.spawn(move || -> Result<()> {
                    for c in shard.iter() {
                        model.predict_batch(c)?;
                    }
                    Ok(())
                })
            })
            .collect();
        for h in handles {
            h.join().expect("shard thread panicked")?;
        }
        Ok::<(), anyhow::Error>(())
    })?;
    Ok(total as f64 / start.elapsed().as_secs_f64())
}

fn main() -> Result<()> {
    // Must precede any rayon use (incl. Model::new): pins the global pool to 1 thread so
    // candle matmul on a plain OS thread runs serially (variant B). Variant A overrides this
    // with its own scoped pools via install().
    rayon::ThreadPoolBuilder::new().num_threads(1).build_global().ok();
    let model = Model::new(
        small_pair(),
        TargetNormalizationConfig::default(),
        vec!["unknown".to_string(), "q exactive hf".to_string()],
        Device::Cpu,
    )?;
    let inputs = digest(8000);
    let batch = 64;
    let chunks = length_sorted_chunks(&inputs, batch);
    println!(
        "digest: {} pseudo-tryptic peptides (len 6-30), batch={}, {} cores available\n",
        inputs.len(),
        batch,
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0)
    );
    model.predict_batch(&inputs[..batch.min(inputs.len())])?; // warm up

    println!("-- A) nested rayon (chunk-parallel; matmul re-enters same pool) --");
    println!("{:>8}  {:>12}  {:>10}  {:>10}", "threads", "pep/s", "ms/pep", "scaling");
    let mut base = 0.0;
    for &t in &[1usize, 2, 4, 8, 16, 20] {
        let pps = throughput_rayon(&model, &chunks, inputs.len(), t)?;
        if t == 1 {
            base = pps;
        }
        println!("{t:>8}  {pps:>12.1}  {:>10.3}  {:>9.2}x", 1000.0 / pps, pps / base);
    }

    // Global rayon is already pinned to 1 thread (top of main).
    println!("\n-- B) intra-op=1 x inter-op=K (global matmul=1 thread, K OS-thread shards) --");
    println!("{:>8}  {:>12}  {:>10}  {:>10}", "osthreads", "pep/s", "ms/pep", "scaling");
    let mut base_b = 0.0;
    for &t in &[1usize, 2, 4, 8, 16, 20] {
        let pps = throughput_osthreads(&model, &chunks, inputs.len(), t)?;
        if t == 1 {
            base_b = pps;
        }
        println!("{t:>8}  {pps:>12.1}  {:>10.3}  {:>9.2}x", 1000.0 / pps, pps / base_b);
    }
    Ok(())
}
