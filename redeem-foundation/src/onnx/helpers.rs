use redeem_onnx::{Attribute, Node, OnnxGraph, Shape, TensorData, TensorElementType, Value};

pub(super) fn add_initializer(graph: &mut OnnxGraph, name: &str, dims: &[usize], values: &[f32]) {
    let dims = dims.iter().map(|dim| *dim as i64).collect::<Vec<_>>();
    if let Ok(tensor) = TensorData::from_f32(name, &dims, values) {
        graph.add_initializer(tensor);
    }
}

/// Emit the numerically stable v0138 Softplus used natively:
/// `relu(x) + log(1 + exp(-beta * |x|)) / beta`, so large logits cannot overflow `exp`.
pub(super) fn add_stable_softplus(
    graph: &mut OnnxGraph,
    prefix: &str,
    input: &str,
    output: &str,
) -> redeem_onnx::Result<()> {
    let beta = format!("{prefix}_softplus_beta");
    let neg_beta = format!("{prefix}_softplus_neg_beta");
    let one = format!("{prefix}_softplus_one");
    for (name, value) in [(&beta, 5.0f32), (&neg_beta, -5.0), (&one, 1.0)] {
        graph.add_initializer(
            TensorData::from_f32(name, &[], &[value])
                .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
        );
    }
    let positive = format!("{prefix}_softplus_positive");
    let abs = format!("{prefix}_softplus_abs");
    let scaled = format!("{prefix}_softplus_scaled");
    let exp = format!("{prefix}_softplus_exp");
    let exp_one = format!("{prefix}_softplus_exp_one");
    let log = format!("{prefix}_softplus_log");
    let tail = format!("{prefix}_softplus_tail");
    add_raw_node(graph, "Relu", &positive, vec![input.into()], vec![]);
    add_raw_node(graph, "Abs", &abs, vec![input.into()], vec![]);
    add_raw_node(graph, "Mul", &scaled, vec![abs, neg_beta], vec![]);
    add_raw_node(graph, "Exp", &exp, vec![scaled], vec![]);
    add_raw_node(graph, "Add", &exp_one, vec![exp, one], vec![]);
    add_raw_node(graph, "Log", &log, vec![exp_one], vec![]);
    add_raw_node(graph, "Div", &tail, vec![log, beta], vec![]);
    add_raw_node(graph, "Add", output, vec![positive, tail], vec![]);
    Ok(())
}

/// Rank-preserving `x @ W^T + b` for inputs of any rank >= 2 (Gemm only accepts rank 2).
pub(super) fn add_batched_linear(
    graph: &mut OnnxGraph,
    input: &str,
    weight: &str,
    bias: &str,
    output: &str,
) -> String {
    let weight_t = format!("{output}_weight_t");
    let matmul = format!("{output}_matmul");
    add_raw_node(
        graph,
        "Transpose",
        &weight_t,
        vec![weight.into()],
        vec![Attribute::ints("perm", vec![1, 0])],
    );
    add_raw_node(
        graph,
        "MatMul",
        &matmul,
        vec![input.into(), weight_t],
        vec![],
    );
    add_raw_node(graph, "Add", output, vec![matmul, bias.into()], vec![]);
    output.to_owned()
}

pub(super) fn add_raw_node(
    graph: &mut OnnxGraph,
    op_type: &str,
    output_name: &str,
    inputs: Vec<String>,
    attributes: Vec<Attribute>,
) {
    let node_name = graph.unique_name(output_name);
    let node = attributes.into_iter().fold(
        Node::new(node_name, op_type, inputs, vec![output_name.to_string()]),
        |node, attr| node.with_attr(attr),
    );
    graph.add_node(node);
}

pub(super) fn add_named_slice_i64(
    graph: &mut OnnxGraph,
    input: &Value,
    starts: &[i64],
    ends: &[i64],
    axes: &[i64],
    output: &str,
    shape: Shape,
) -> Value {
    let starts_name = format!("{output}.starts");
    let ends_name = format!("{output}.ends");
    let axes_name = format!("{output}.axes");
    for (name, values) in [
        (starts_name.as_str(), starts),
        (ends_name.as_str(), ends),
        (axes_name.as_str(), axes),
    ] {
        if let Ok(tensor) = TensorData::from_i64(name, &[values.len() as i64], values) {
            graph.add_initializer(tensor);
        }
    }
    add_raw_node(
        graph,
        "Slice",
        output,
        vec![input.name.clone(), starts_name, ends_name, axes_name],
        vec![],
    );
    Value::new(output, TensorElementType::Float32, shape)
}

/// Add a one-axis Slice whose end is read from a runtime input dimension.
pub(super) fn add_runtime_end_slice(
    graph: &mut OnnxGraph,
    input: &Value,
    start: i64,
    axis: i64,
    end_source: &Value,
    output: &str,
    shape: Shape,
    subtract_one: bool,
) -> Value {
    let prefix = output.replace('.', "_");
    let axis_index = format!("{prefix}.axis_index");
    let start_name = format!("{prefix}.start");
    let axis_name = format!("{prefix}.axis");
    let step_name = format!("{prefix}.step");
    let unsqueeze_axes = format!("{prefix}.unsqueeze_axes");
    let minus_one = format!("{prefix}.minus_one");
    graph.add_initializer(
        TensorData::from_i64(&axis_index, &[], &[axis]).expect("valid runtime slice axis"),
    );
    graph.add_initializer(
        TensorData::from_i64(&start_name, &[1], &[start]).expect("valid runtime slice start"),
    );
    graph.add_initializer(
        TensorData::from_i64(&axis_name, &[1], &[axis]).expect("valid runtime slice axis vector"),
    );
    graph.add_initializer(
        TensorData::from_i64(&step_name, &[1], &[1]).expect("valid runtime slice step"),
    );
    graph.add_initializer(
        TensorData::from_i64(&unsqueeze_axes, &[1], &[0]).expect("valid runtime unsqueeze axis"),
    );
    if subtract_one {
        graph.add_initializer(
            TensorData::from_i64(&minus_one, &[], &[1]).expect("valid runtime slice decrement"),
        );
    }
    add_raw_node(
        graph,
        "Shape",
        &format!("{prefix}.shape"),
        vec![end_source.name.clone()],
        vec![],
    );
    add_raw_node(
        graph,
        "Gather",
        &format!("{prefix}.end_scalar"),
        vec![format!("{prefix}.shape"), axis_index],
        vec![Attribute::int("axis", 0)],
    );
    let end_scalar = if subtract_one {
        let name = format!("{prefix}.end_scalar_minus_one");
        add_raw_node(
            graph,
            "Sub",
            &name,
            vec![format!("{prefix}.end_scalar"), minus_one],
            vec![],
        );
        name
    } else {
        format!("{prefix}.end_scalar")
    };
    add_raw_node(
        graph,
        "Unsqueeze",
        &format!("{prefix}.end"),
        vec![end_scalar, unsqueeze_axes],
        vec![],
    );
    add_raw_node(
        graph,
        "Slice",
        output,
        vec![
            input.name.clone(),
            start_name,
            format!("{prefix}.end"),
            axis_name,
            step_name,
        ],
        vec![],
    );
    Value::new(output, TensorElementType::Float32, shape)
}

pub(super) fn add_named_squeeze_axes(
    graph: &mut OnnxGraph,
    input: &Value,
    axes: &[i64],
    output: &str,
    shape: Shape,
) -> Value {
    let axes_name = format!("{output}.axes");
    if let Ok(tensor) = TensorData::from_i64(&axes_name, &[axes.len() as i64], axes) {
        graph.add_initializer(tensor);
    }
    add_raw_node(
        graph,
        "Squeeze",
        output,
        vec![input.name.clone(), axes_name],
        vec![],
    );
    Value::new(output, TensorElementType::Float32, shape)
}

