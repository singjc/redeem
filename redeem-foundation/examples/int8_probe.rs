//! int8 (Q8_0) feasibility micro-probe for the small_pair student's linear layers.
//! Before refactoring the model to quantized matmuls, measure whether candle's Q8_0 QMatMul
//! is actually faster than f32 matmul AT THIS MODEL'S SHAPES (dims 64-320), and how much
//! numerical error it adds. Q8_0 needs the contraction (in) dim divisible by 32, so the
//! pair_dim=24 projections can't use it -- only the 160/320/64-in matmuls are candidates.
//! Run: `cargo run --release --example int8_probe`.
use anyhow::Result;
use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{Device, Module, Tensor};
use std::time::Instant;

fn bench(name: &str, rows: usize, in_dim: usize, out_dim: usize, reps: usize) -> Result<()> {
    let dev = &Device::Cpu;
    // Weight [out, in] (Linear convention); activations x [rows, in].
    let w = Tensor::randn(0f32, 0.1, (out_dim, in_dim), dev)?;
    let x = Tensor::randn(0f32, 1.0, (rows, in_dim), dev)?;

    // f32 reference: x @ w^T -> [rows, out].
    let wt = w.t()?.contiguous()?;
    let f32_out = x.matmul(&wt)?;
    for _ in 0..2 {
        let _ = x.matmul(&wt)?;
    }
    let t0 = Instant::now();
    for _ in 0..reps {
        let _ = x.matmul(&wt)?;
    }
    let f32_ms = t0.elapsed().as_secs_f64() / reps as f64 * 1000.0;

    // Q8_0 quantized weight; QMatMul.forward(x) computes x @ w^T.
    let qt = QTensor::quantize(&w, GgmlDType::Q8_0)?;
    let qmm = QMatMul::from_qtensor(qt)?;
    let q_out = qmm.forward(&x)?;
    for _ in 0..2 {
        let _ = qmm.forward(&x)?;
    }
    let t1 = Instant::now();
    for _ in 0..reps {
        let _ = qmm.forward(&x)?;
    }
    let q_ms = t1.elapsed().as_secs_f64() / reps as f64 * 1000.0;

    // Relative error: ||q - f32|| / ||f32||.
    let diff = (&q_out - &f32_out)?.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
    let base = f32_out.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
    let rel = diff / base.max(1e-9);

    println!(
        "{name:18} rows={rows:>6} {in_dim:>4}->{out_dim:<4}  f32={f32_ms:7.3}ms  q8={q_ms:7.3}ms  speedup={:5.2}x  relerr={rel:.4}",
        f32_ms / q_ms
    );
    Ok(())
}

fn main() -> Result<()> {
    println!("Q8_0 vs f32 matmul at small_pair linear shapes (CPU, single matmul call)\n");
    // (name, rows, in, out) -- rows ~ batch(64) x tokens; pair rows ~ batch x tokens^2.
    let cases = [
        ("resid_ff_up", 1408, 160, 320),
        ("resid_ff_down", 1408, 320, 160),
        ("attn_proj", 1408, 160, 160),
        ("attn_proj_big", 4096, 160, 160),
        ("pair_transition", 30000, 64, 64),
        ("llm_ref_4096", 4096, 4096, 4096), // sanity: shape where Q8_0 is known to win
    ];
    for (name, rows, in_dim, out_dim) in cases {
        let reps = if rows * in_dim * out_dim > 50_000_000 { 5 } else { 50 };
        bench(name, rows, in_dim, out_dim, reps)?;
    }
    Ok(())
}
