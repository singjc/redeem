# redeem-onnx

Shared ONNX graph export primitives for ReDeeM models. This is the only crate in the
workspace that depends on the git-only `candle-onnx-export` fork
(`github.com/singjc/candle`, branch `add/candle-onnx-export`). Model crates use the
re-exports here so they never declare that dependency themselves.

## Contents

- Re-exports from `candle-onnx-export`: `OnnxGraph`, `Node`, `Value`, `Shape`, `Dim`,
  `TensorData`, `TensorElementType`, `Attribute`, `ExportOptions`, `ops`, `Error`, `Result`.
- `graph` (also re-exported at the root): helpers that append ONNX nodes to an `OnnxGraph`.
  - `add_initializer` (f32 constant), `add_raw_node`
  - `add_batched_linear` (rank-preserving `x @ W^T + b`, since `Gemm` is rank 2 only)
  - `add_stable_softplus` (overflow-safe Softplus matching the native model)
  - `add_named_slice_i64`, `add_runtime_end_slice`, `add_named_squeeze_axes`
- `TensorTable`: a named checkpoint tensor map (`from_tensors`, `tensor`,
  `initializer`) that converts Candle tensors (f32, f64, u8, u32, i64) into ONNX
  initializers.

## Features

None. Consumers make this crate optional, for example `redeem-foundation`'s
`onnx-export` feature.

## Usage

```rust,ignore
use redeem_onnx::{
    add_batched_linear, add_initializer, Dim, ExportOptions, OnnxGraph, Shape,
    TensorElementType, Value,
};

let mut graph = OnnxGraph::new("tiny_linear");
graph.add_input(
    "x",
    TensorElementType::Float32,
    Shape::from_dims([Dim::from("batch"), Dim::from("tokens"), Dim::from(4usize)]),
);
add_initializer(&mut graph, "w", &[2, 4], &[0.1; 8]);
add_initializer(&mut graph, "b", &[2], &[0.0, 1.0]);
let y = add_batched_linear(&mut graph, "x", "w", "b", "y");
graph.add_output(Value::new(
    y,
    TensorElementType::Float32,
    Shape::from_dims([Dim::from("batch"), Dim::from("tokens"), Dim::from(2usize)]),
));
graph.save("tiny_linear.onnx", ExportOptions::default())?;
```

## Related crates

- `redeem-foundation`: with the `onnx-export` feature, lowers the foundation model to
  ONNX graphs (`src/onnx/`) using these helpers. Its own `TensorTable` wraps this one.
- `redeem-foundation-featurizer`: built with `default-features = false`, it produces the
  plain `Vec` inputs an ONNX host needs without Candle.
