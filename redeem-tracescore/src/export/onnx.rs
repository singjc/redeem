//! ONNX export by explicit graph emission (no tracing).
//!
//! The graph mirrors `TraceScoreModel::forward` op by op, with the input normalisation baked in, so
//! OpenDIA feeds raw values. Inputs: `frag [B,12,32,8]`, `ms1 [B,3,32]`, `fmeta [B,12,5]`,
//! `scalars [B,K]`, `run [B,R]`. Outputs: `logit [B]`, `embedding [B,E]`. All dimensions except the
//! batch are fixed (OpenDIA reads K, R and E from the graph).

use anyhow::{Context, Result};
use candle_core::Device;
use candle_onnx_export::{
    ops, Dim, ExportOptions, OnnxGraph, Shape, TensorData, TensorElementType, Value,
};
use std::collections::HashMap;
use std::path::Path;

use crate::building_blocks::fragment_attention::LAYER_NORM_EPS;
use crate::checkpoint;
use crate::config::ModelConfig;
use crate::{FMETA, FRAGMENTS, IM_BINS, MS1_CHANNELS, RT_BINS};

type R<T> = std::result::Result<T, candle_onnx_export::Error>;

struct Emitter {
    g: OnnxGraph,
    weights: HashMap<String, (Vec<usize>, Vec<f32>)>,
    n: usize,
}

impl Emitter {
    fn name(&mut self, base: &str) -> String {
        self.n += 1;
        format!("{base}_{}", self.n)
    }

    fn init(&mut self, name: &str, dims: &[usize], values: &[f32]) -> R<()> {
        if !self.g.has_initializer(name) {
            let d: Vec<i64> = dims.iter().map(|&x| x as i64).collect();
            self.g
                .add_initializer(TensorData::from_f32(name, &d, values)?);
        }
        Ok(())
    }

    fn constant(&mut self, value: f32) -> R<String> {
        let name = self.name("const");
        self.init(&name, &[1], &[value])?;
        Ok(name)
    }

    /// Adds a checkpoint tensor as an initializer under its own name.
    fn weight(&mut self, name: &str) -> R<String> {
        let (dims, values) = self
            .weights
            .get(name)
            .cloned()
            .ok_or_else(|| candle_onnx_export::Error::MissingTensor(name.to_string()))?;
        self.init(name, &dims, &values)?;
        Ok(name.to_string())
    }

    /// `Gemm` linear layer for 2-D inputs.
    fn linear2d(&mut self, x: Value, prefix: &str, out: Option<&str>) -> R<Value> {
        let w = self.weight(&format!("{prefix}.weight"))?;
        let b = self.weight(&format!("{prefix}.bias"))?;
        let o = out.map(str::to_string).unwrap_or_else(|| self.name(prefix));
        ops::linear(&mut self.g, x, &w, Some(&b), &o)
    }

    /// `MatMul` + `Add` linear layer over the last axis of an N-D input.
    fn linear_nd(&mut self, x: Value, prefix: &str) -> R<Value> {
        let (dims, values) = self
            .weights
            .get(&format!("{prefix}.weight"))
            .cloned()
            .ok_or_else(|| candle_onnx_export::Error::MissingTensor(format!("{prefix}.weight")))?;
        let (out, inp) = (dims[0], dims[1]);
        let mut t = vec![0.0f32; values.len()];
        for o in 0..out {
            for i in 0..inp {
                t[i * out + o] = values[o * inp + i];
            }
        }
        let wt = format!("{prefix}.weight_t");
        self.init(&wt, &[inp, out], &t)?;
        let b = self.weight(&format!("{prefix}.bias"))?;
        let mm = self.name(prefix);
        let y = ops::matmul(&mut self.g, x, wt.as_str(), &mm)?;
        let o = self.name(prefix);
        ops::add(&mut self.g, y, b.as_str(), &o)
    }

    fn conv1d(&mut self, x: Value, prefix: &str, pad: i64) -> R<Value> {
        let w = self.weight(&format!("{prefix}.weight"))?;
        let b = self.weight(&format!("{prefix}.bias"))?;
        let o = self.name(prefix);
        ops::conv1d(&mut self.g, x, &w, Some(&b), [pad, pad], [1], &o)
    }

    fn conv1d_strided(&mut self, x: Value, prefix: &str, pad: i64, stride: i64) -> R<Value> {
        let w = self.weight(&format!("{prefix}.weight"))?;
        let b = self.weight(&format!("{prefix}.bias"))?;
        let o = self.name(prefix);
        ops::conv1d(&mut self.g, x, &w, Some(&b), [pad, pad], [stride], &o)
    }

    fn gelu(&mut self, x: Value) -> R<Value> {
        let o = self.name("gelu");
        ops::gelu_erf(&mut self.g, x, &o)
    }

    fn layer_norm(&mut self, x: Value, prefix: &str) -> R<Value> {
        let w = self.weight(&format!("{prefix}.weight"))?;
        let b = self.weight(&format!("{prefix}.bias"))?;
        let o = self.name(prefix);
        ops::layer_normalization(
            &mut self.g,
            x,
            w.as_str(),
            Some(b.as_str()),
            -1,
            LAYER_NORM_EPS as f32,
            &o,
        )
    }

    fn binary(&mut self, op: &str, a: Value, b: &str) -> R<Value> {
        let o = self.name(op);
        match op {
            "add" => ops::add(&mut self.g, a, b, &o),
            "sub" => ops::sub(&mut self.g, a, b, &o),
            "mul" => ops::mul(&mut self.g, a, b, &o),
            "div" => ops::div(&mut self.g, a, b, &o),
            _ => unreachable!(),
        }
    }

    fn binary_v(&mut self, op: &str, a: Value, b: Value) -> R<Value> {
        let o = self.name(op);
        match op {
            "add" => ops::add(&mut self.g, a, b, &o),
            "mul" => ops::mul(&mut self.g, a, b, &o),
            "div" => ops::div(&mut self.g, a, b, &o),
            _ => unreachable!(),
        }
    }

    /// `(x - mean) * inv_std` with vector constants.
    fn normalise(&mut self, x: Value, name: &str, mean: &[f32], inv: &[f32]) -> R<Value> {
        let m = format!("{name}_mean");
        let s = format!("{name}_inv_std");
        self.init(&m, &[mean.len()], mean)?;
        self.init(&s, &[inv.len()], inv)?;
        let x = self.binary("sub", x, &m)?;
        self.binary("mul", x, &s)
    }

    fn reshape(&mut self, x: Value, dims: &[i64], out: Option<&str>) -> R<Value> {
        let o = out
            .map(str::to_string)
            .unwrap_or_else(|| self.name("reshape"));
        ops::reshape_to(&mut self.g, x, dims, &o)
    }
}

/// Builds the ONNX graph of a checkpoint.
pub fn build_graph(
    cfg: &ModelConfig,
    weights: HashMap<String, (Vec<usize>, Vec<f32>)>,
) -> R<OnnxGraph> {
    let mut e = Emitter {
        g: OnnxGraph::new("redeem_tracescore"),
        weights,
        n: 0,
    };
    let batch = || Dim::from("batch");
    let f32t = TensorElementType::Float32;
    let frag = e.g.add_input(
        "frag",
        f32t,
        Shape::from_dims([
            batch(),
            Dim::from(FRAGMENTS),
            Dim::from(RT_BINS),
            Dim::from(IM_BINS),
        ]),
    );
    let ms1 = e.g.add_input(
        "ms1",
        f32t,
        Shape::from_dims([batch(), Dim::from(MS1_CHANNELS), Dim::from(RT_BINS)]),
    );
    let fmeta = e.g.add_input(
        "fmeta",
        f32t,
        Shape::from_dims([batch(), Dim::from(FRAGMENTS), Dim::from(FMETA)]),
    );
    let scalars = e.g.add_input(
        "scalars",
        f32t,
        Shape::from_dims([batch(), Dim::from(cfg.scalars())]),
    );
    let run = e.g.add_input(
        "run",
        f32t,
        Shape::from_dims([batch(), Dim::from(cfg.runs())]),
    );
    let pad = (cfg.kernel / 2) as i64;

    // Library-intensity bias [B,1,12].
    let o = e.name("lib");
    let lib = ops::slice_i64(&mut e.g, fmeta.clone(), &[0], &[1], Some(&[2]), None, &o)?;
    let o = e.name("lib");
    let lib = ops::squeeze_axes(&mut e.g, lib, &[2], &o)?;
    let o = e.name("lib");
    let lib = ops::relu(&mut e.g, lib, &o)?;
    let o = e.name("lib_total");
    let total = ops::reduce_sum_axes(&mut e.g, lib.clone(), &[1], true, &o)?;
    let c = e.constant(1e-6)?;
    let total = e.binary("add", total, &c)?;
    let frac = e.binary_v("div", lib, total)?;
    let c = e.constant(1e-4)?;
    let frac = e.binary("add", frac, &c)?;
    let o = e.name("bias");
    let bias = ops::log(&mut e.g, frac, &o)?;
    let o = e.name("bias");
    let bias = ops::unsqueeze_axes(&mut e.g, bias, &[1], &o)?;

    // Fragment encoder.
    let fm = e.normalise(fmeta, "fmeta", &cfg.fmeta_mean, &cfg.fmeta_inv_std)?;
    let o = e.name("frag_t");
    let x = ops::transpose(&mut e.g, frag, &[0, 1, 3, 2], &o)?;
    let x = e.reshape(x, &[-1, IM_BINS as i64, RT_BINS as i64], None)?;
    let x = e.conv1d(x, "encoder.conv1", pad)?;
    let x = e.gelu(x)?;
    let x = e.conv1d_strided(x, "encoder.conv2", pad, cfg.conv_stride as i64)?;
    let x = e.gelu(x)?;
    let x = e.reshape(
        x,
        &[
            -1,
            FRAGMENTS as i64,
            (cfg.conv_channels * cfg.conv_bins()) as i64,
        ],
        None,
    )?;
    let x = e.linear_nd(x, "encoder.proj")?;
    let m = e.linear_nd(fm, "encoder.meta")?;
    let mut h = e.binary_v("add", x, m)?;

    // Attention blocks.
    let scale = e.constant((1.0 / (cfg.d_model as f64).sqrt()) as f32)?;
    for i in 0..cfg.blocks {
        let p = format!("block{i}");
        let q = e.linear_nd(h.clone(), &format!("{p}.q"))?;
        let k = e.linear_nd(h.clone(), &format!("{p}.k"))?;
        let v = e.linear_nd(h.clone(), &format!("{p}.v"))?;
        let o = e.name("kt");
        let kt = ops::transpose(&mut e.g, k, &[0, 2, 1], &o)?;
        let o = e.name("scores");
        let s = ops::matmul(&mut e.g, q, kt, &o)?;
        let s = e.binary("mul", s, &scale)?;
        let s = e.binary_v("add", s, bias.clone())?;
        let o = e.name("attn");
        let a = ops::softmax(&mut e.g, s, -1, &o)?;
        let o = e.name("attn_v");
        let a = ops::matmul(&mut e.g, a, v, &o)?;
        let a = e.linear_nd(a, &format!("{p}.o"))?;
        let x = e.binary_v("add", h, a)?;
        let x = e.layer_norm(x, &format!("{p}.ln1"))?;
        let f = e.linear_nd(x.clone(), &format!("{p}.ff1"))?;
        let f = e.gelu(f)?;
        let f = e.linear_nd(f, &format!("{p}.ff2"))?;
        let x = e.binary_v("add", x, f)?;
        h = e.layer_norm(x, &format!("{p}.ln2"))?;
    }
    let o = e.name("pool_w");
    let w = ops::softmax(&mut e.g, bias, -1, &o)?;
    let o = e.name("pooled");
    let pooled = ops::matmul(&mut e.g, w, h, &o)?;
    let pooled = e.reshape(pooled, &[-1, cfg.d_model as i64], None)?;

    // MS1 and scalar context.
    let ms1_scale = e.constant(cfg.ms1_scale)?;
    let ms1 = e.binary("mul", ms1, &ms1_scale)?;
    let m = e.conv1d(ms1, "ms1.conv", pad)?;
    let m = e.gelu(m)?;
    let m = e.reshape(m, &[-1, (cfg.ms1_channels * RT_BINS) as i64], None)?;
    let m = e.linear2d(m, "ms1.proj", None)?;
    let m = e.gelu(m)?;
    let s = e.normalise(scalars, "scalars", &cfg.scalar_mean, &cfg.scalar_inv_std)?;
    let s = e.linear2d(s, "context", None)?;
    let s = e.gelu(s)?;
    let o = e.name("fused");
    let z = ops::concat(&mut e.g, &[pooled, m, s], 1, &o)?;

    // FiLM on the run descriptors.
    let width = cfg.fused() as i64;
    let r = e.normalise(run, "run", &cfg.run_mean, &cfg.run_inv_std)?;
    let film = e.linear2d(r, "film.proj", None)?;
    let o = e.name("gamma");
    let gamma = ops::slice_i64(&mut e.g, film.clone(), &[0], &[width], Some(&[1]), None, &o)?;
    let one = e.constant(1.0)?;
    let gamma = e.binary("add", gamma, &one)?;
    let o = e.name("beta");
    let beta = ops::slice_i64(&mut e.g, film, &[width], &[2 * width], Some(&[1]), None, &o)?;
    let z = e.binary_v("mul", z, gamma)?;
    let z = e.binary_v("add", z, beta)?;

    // Heads.
    let hh = e.linear2d(z.clone(), "head1", None)?;
    let hh = e.gelu(hh)?;
    let l = e.linear2d(hh, "head2", None)?;
    let logit = e.reshape(l, &[-1], Some("logit"))?;
    let emb = e.linear2d(z, "embed", Some("embedding"))?;
    e.g.add_output(Value::new(logit.name, f32t, Shape::from_dims([batch()])));
    e.g.add_output(Value::new(
        emb.name,
        f32t,
        Shape::from_dims([batch(), Dim::from(cfg.embedding)]),
    ));
    Ok(e.g)
}

/// Exports `<checkpoint>/model.safetensors` to `out` and writes `<out>.json` with the input names.
pub fn export(checkpoint_dir: &Path, out: &Path) -> Result<()> {
    let (model, varmap) = checkpoint::load(checkpoint_dir, &Device::Cpu)?;
    let mut weights = HashMap::new();
    for (name, var) in varmap
        .data()
        .lock()
        .map_err(|_| anyhow::anyhow!("varmap lock"))?
        .iter()
    {
        let t = var.as_tensor();
        weights.insert(
            name.clone(),
            (t.dims().to_vec(), t.flatten_all()?.to_vec1::<f32>()?),
        );
    }
    let graph = build_graph(&model.cfg, weights).map_err(|e| anyhow::anyhow!("{e}"))?;
    graph
        .save(out, ExportOptions::default())
        .map_err(|e| anyhow::anyhow!("{e}"))
        .with_context(|| format!("write {}", out.display()))?;
    let sidecar = serde_json::json!({
        "version": 2,
        "scalars": model.cfg.scalar_names,
        "run": model.cfg.run_names,
        "embedding": model.cfg.embedding,
    });
    std::fs::write(
        format!("{}.json", out.display()),
        serde_json::to_vec_pretty(&sidecar)?,
    )?;
    Ok(())
}
