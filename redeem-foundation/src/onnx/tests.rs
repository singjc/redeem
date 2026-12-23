#[cfg(test)]
mod tests {
    use crate::onnx::*;
    use crate::{FoundationCheckpointMetadata, FoundationExportManifest, FoundationModelConfig, FoundationTargetNormalizationConfig};
    use candle_core::{DType, Device, Tensor};
    use redeem_onnx::{Attribute, Dim, Node, OnnxGraph, Shape, TensorData, TensorElementType, Value};
    use redeem_onnx::graph::*;
    use crate::onnx::context::v3_pair_encoder_decomposition;
    use std::collections::HashMap;

    fn metadata() -> FoundationCheckpointMetadata {
        FoundationCheckpointMetadata::new(
            FoundationModelConfig::default(),
            FoundationTargetNormalizationConfig::default(),
            vec!["unknown".to_string()],
        )
    }

    fn tensor_table() -> FoundationTensorTable {
        let tensor = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (2, 2), &Device::Cpu).unwrap();
        FoundationTensorTable::from_tensors(HashMap::from([(
            "heads.rt.weight".to_string(),
            tensor,
        )]))
    }

    #[test]
    fn instrument_present_is_masked_where_the_alias_is_unknown() {
        use crate::acquisition_context::FoundationInstrumentContextSpec;
        let mut metadata = metadata();
        metadata.model.peptide.instrument_vocab_size = 4;
        metadata.model.peptide.instrument_context = Some(FoundationInstrumentContextSpec {
            component_names: vec!["instrument_model".into()],
            component_cardinalities: vec![4],
            components: vec![vec![0], vec![1], vec![2], vec![3]],
            parents: vec![0, 0, 0, 0],
            // Context 1 is untrained and resolves to unknown; context 3 reads context 2.
            inference_ids: vec![0, 0, 2, 2],
        });
        let mut graph = build_foundation_input_graph(&metadata);
        append_instrument_present_resolution(&mut graph, &metadata).unwrap();
        let known = graph
            .initializers()
            .iter()
            .find(|init| init.tensor.name == "instrument_present_resolve.known")
            .expect("known table");
        let values: Vec<f32> = known
            .tensor
            .raw_data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(values, [0.0, 0.0, 1.0, 1.0]);
        let mul = graph
            .nodes()
            .iter()
            .find(|node| node.outputs == [INSTRUMENT_PRESENT_RESOLVED])
            .expect("resolved presence node");
        assert_eq!(mul.op_type, "Mul");
        assert_eq!(mul.inputs[0], "instrument_present");

        // Without a structured context only id 0 is unknown.
        let mut plain = super::tests::metadata();
        plain.model.peptide.instrument_vocab_size = 3;
        let mut graph = build_foundation_input_graph(&plain);
        append_instrument_present_resolution(&mut graph, &plain).unwrap();
        let known = graph
            .initializers()
            .iter()
            .find(|init| init.tensor.name == "instrument_present_resolve.known")
            .unwrap();
        assert_eq!(known.tensor.raw_data[..4], 0f32.to_le_bytes());
        assert_eq!(known.tensor.raw_data[4..8], 1f32.to_le_bytes());
    }

    #[test]
    fn tensor_table_supplies_required_initializer_by_opaque_name() {
        let initializer = tensor_table()
            .initializer("heads.rt.weight", "onnx.rt.weight")
            .unwrap();
        assert_eq!(initializer.name, "onnx.rt.weight");
        assert_eq!(initializer.dims, vec![2, 2]);
        assert_eq!(initializer.elem_type, TensorElementType::Float32);
        assert_eq!(initializer.raw_data.len(), 4 * std::mem::size_of::<f32>());
    }

    #[test]
    fn tensor_table_preserves_shape_and_dtype() {
        let tensor = Tensor::from_vec(vec![1u32, 2, 3], (3,), &Device::Cpu).unwrap();
        let table =
            FoundationTensorTable::from_tensors(HashMap::from([("ids".to_string(), tensor)]));
        let initializer = table.initializer("ids", "ids").unwrap();
        assert_eq!(initializer.dims, vec![3]);
        assert_eq!(initializer.elem_type, TensorElementType::Uint32);
        assert_eq!(
            initializer.raw_data,
            [1u32, 2, 3]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn tensor_table_reports_missing_required_tensor() {
        let error = tensor_table()
            .initializer("heads.ccs.weight", "onnx.ccs.weight")
            .unwrap_err();
        assert!(error
            .to_string()
            .contains("missing Foundation checkpoint tensor `heads.ccs.weight`"));
    }

    #[test]
    fn rt_head_is_a_real_checkpoint_backed_gemm_slice() {
        let metadata = metadata();
        let mut initializers = FoundationExportInitializers::with_zero_heads(&metadata.model);
        initializers.rt_weight[0] = 2.0;
        initializers.rt_bias[0] = -1.0;
        let graph = build_foundation_rt_head_graph(&metadata, &initializers).unwrap();

        assert_eq!(graph.name(), "redeem_foundation_rt_head");
        assert_eq!(graph.inputs()[0].name, "peptide_representation");
        assert_eq!(graph.outputs()[0].name, "rt");
        assert_eq!(graph.outputs()[0].shape.dims.len(), 2);
        assert_eq!(graph.nodes().len(), 1);
        assert_eq!(graph.nodes()[0].op_type, "Gemm");
        assert_eq!(
            graph.nodes()[0].inputs,
            ["peptide_representation", "heads.rt.weight", "heads.rt.bias"]
        );
        assert!(graph.has_initializer("heads.rt.weight"));
        assert!(graph.has_initializer("heads.rt.bias"));
    }

    #[test]
    fn rt_head_rejects_mismatched_checkpoint_shapes() {
        let metadata = metadata();
        let mut initializers = FoundationExportInitializers::with_zero_heads(&metadata.model);
        initializers.rt_weight.pop();
        let error = build_foundation_rt_head_graph(&metadata, &initializers).unwrap_err();
        assert!(error.to_string().contains("RT weight"));
    }

    #[test]
    fn rt_specialist_extracts_rt_and_global_tokens_and_emits_scalar() {
        let metadata = metadata();
        let d = metadata.model.peptide.model_dim;
        let h = metadata.model.specialists.mlp_hidden_dim;
        let b = metadata.model.specialists.mlp_bottleneck_dim;
        let tensors = HashMap::from([
            (
                "specialists.rt.hidden.weight".to_string(),
                Tensor::zeros((h, 2 * d + 6), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "specialists.rt.hidden.bias".to_string(),
                Tensor::zeros(h, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "specialists.rt.bottleneck.weight".to_string(),
                Tensor::zeros((b, h), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "specialists.rt.bottleneck.bias".to_string(),
                Tensor::zeros(b, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "specialists.rt.output.weight".to_string(),
                Tensor::zeros((1, b), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "specialists.rt.output.bias".to_string(),
                Tensor::zeros(1, DType::F32, &Device::Cpu).unwrap(),
            ),
        ]);
        let graph = build_foundation_rt_specialist_graph(
            &metadata,
            &FoundationTensorTable::from_tensors(tensors),
        )
        .unwrap();
        assert_eq!(graph.inputs()[0].shape.dims.len(), 3);
        assert_eq!(
            graph.inputs()[1].shape.dims,
            vec![Dim::from("batch"), Dim::from(6usize)]
        );
        assert_eq!(graph.outputs()[0].name, "rt");
        assert_eq!(
            graph.outputs()[0].shape.dims,
            vec![Dim::from("batch"), Dim::from(1usize)]
        );
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|node| node.op_type == "Slice")
                .count(),
            2
        );
        assert!(graph.has_initializer("specialists.rt.hidden.weight"));
        assert!(graph.has_initializer("specialists.rt.bottleneck.weight"));
        assert!(graph.has_initializer("specialists.rt.output.weight"));
    }

    #[test]
    fn rt_specialist_rejects_checkpoint_shape_mismatch() {
        let metadata = metadata();
        let d = metadata.model.peptide.model_dim;
        let h = metadata.model.specialists.mlp_hidden_dim;
        let b = metadata.model.specialists.mlp_bottleneck_dim;
        let mut tensors = HashMap::new();
        tensors.insert(
            "specialists.rt.hidden.weight".to_string(),
            Tensor::zeros((h, 2 * d + 5), DType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "specialists.rt.hidden.bias".to_string(),
            Tensor::zeros(h, DType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "specialists.rt.bottleneck.weight".to_string(),
            Tensor::zeros((b, h), DType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "specialists.rt.bottleneck.bias".to_string(),
            Tensor::zeros(b, DType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "specialists.rt.output.weight".to_string(),
            Tensor::zeros((1, b), DType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "specialists.rt.output.bias".to_string(),
            Tensor::zeros(1, DType::F32, &Device::Cpu).unwrap(),
        );
        let error = build_foundation_rt_specialist_graph(
            &metadata,
            &FoundationTensorTable::from_tensors(tensors),
        )
        .unwrap_err();
        assert!(error.to_string().contains("specialists.rt.hidden.weight"));
    }

    #[test]
    fn atom_input_is_a_checkpoint_backed_gemm_slice() {
        let metadata = metadata();
        let features = metadata.model.peptide.atom_feature_dim;
        let hidden = metadata.model.peptide.graph_hidden_dim;
        let tensors = FoundationTensorTable::from_tensors(HashMap::from([
            (
                "chemistry.atom_input.weight".to_string(),
                Tensor::zeros((hidden, features), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "chemistry.atom_input.bias".to_string(),
                Tensor::zeros(hidden, DType::F32, &Device::Cpu).unwrap(),
            ),
        ]));
        let graph = build_foundation_atom_input_gemm_graph(&metadata, &tensors).unwrap();

        assert_eq!(graph.name(), "redeem_foundation_atom_input_gemm");
        assert_eq!(graph.inputs()[0].name, "atom_features_flat");
        assert_eq!(graph.outputs()[0].name, "atom_hidden");
        assert_eq!(graph.nodes().len(), 1);
        assert_eq!(graph.nodes()[0].op_type, "Gemm");
        assert_eq!(
            graph.nodes()[0].inputs,
            [
                "atom_features_flat",
                "chemistry.atom_input.weight",
                "chemistry.atom_input.bias"
            ]
        );
    }

    #[test]
    fn atom_mask_is_applied_to_four_dimensional_atom_hidden_state() {
        let metadata = metadata();
        let graph = build_foundation_atom_mask_graph(&metadata).unwrap();

        assert_eq!(graph.name(), "redeem_foundation_atom_mask");
        assert_eq!(graph.inputs().len(), 2);
        assert_eq!(graph.inputs()[0].name, "atom_hidden");
        assert_eq!(graph.inputs()[0].shape.dims.len(), 4);
        assert_eq!(graph.inputs()[1].name, "atom_mask");
        assert_eq!(graph.inputs()[1].shape.dims.len(), 3);
        assert_eq!(graph.outputs()[0].name, "masked_atom_hidden");
        assert_eq!(graph.outputs()[0].shape.dims.len(), 4);
        assert_eq!(
            graph
                .nodes()
                .iter()
                .map(|node| node.op_type.as_str())
                .collect::<Vec<_>>(),
            ["Unsqueeze", "Mul"]
        );
        assert_eq!(
            graph.nodes()[1].inputs,
            ["atom_hidden", "atom_mask_expanded"]
        );
    }

    #[test]
    fn masked_residual_is_checkpoint_backed_and_masked() {
        let metadata = metadata();
        let hidden = metadata.model.peptide.graph_hidden_dim;
        let mut tensors = HashMap::new();
        tensors.insert(
            "chemistry.graph.0.output.weight".to_string(),
            Tensor::zeros((hidden, hidden), DType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "chemistry.graph.0.output.bias".to_string(),
            Tensor::zeros(hidden, DType::F32, &Device::Cpu).unwrap(),
        );
        let graph = build_foundation_masked_linear_residual_graph(
            &metadata,
            &FoundationTensorTable::from_tensors(tensors),
            "chemistry.graph.0.output.weight",
            "chemistry.graph.0.output.bias",
        )
        .unwrap();

        assert_eq!(graph.inputs().len(), 2);
        assert_eq!(graph.outputs()[0].name, "masked_residual");
        assert_eq!(
            graph
                .nodes()
                .iter()
                .map(|node| node.op_type.as_str())
                .collect::<Vec<_>>(),
            ["Gemm", "Add", "Mul"]
        );
        assert!(graph.has_initializer("layer.weight"));
        assert!(graph.has_initializer("layer.bias"));
    }

    #[test]
    fn masked_residual_rejects_checkpoint_shape_mismatch() {
        let metadata = metadata();
        let hidden = metadata.model.peptide.graph_hidden_dim;
        let tensors = FoundationTensorTable::from_tensors(HashMap::from([
            (
                "weight".to_string(),
                Tensor::zeros((hidden, hidden - 1), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "bias".to_string(),
                Tensor::zeros(hidden, DType::F32, &Device::Cpu).unwrap(),
            ),
        ]));
        let error =
            build_foundation_masked_linear_residual_graph(&metadata, &tensors, "weight", "bias")
                .unwrap_err();
        assert!(error.to_string().contains("expected"));
    }

    #[test]
    fn graph_to_residue_pooling_is_checkpoint_backed() {
        let metadata = metadata();
        let graph_hidden = metadata.model.peptide.graph_hidden_dim;
        let features = metadata.model.peptide.atom_feature_dim;
        let model_dim = metadata.model.peptide.model_dim;
        let tensors = FoundationTensorTable::from_tensors(HashMap::from([
            (
                "chemistry.graph_to_residue.weight".to_string(),
                Tensor::zeros((model_dim, graph_hidden), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "chemistry.graph_to_residue.bias".to_string(),
                Tensor::zeros(model_dim, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "chemistry.raw_to_residue.weight".to_string(),
                Tensor::zeros((model_dim, features), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "chemistry.raw_to_residue.bias".to_string(),
                Tensor::zeros(model_dim, DType::F32, &Device::Cpu).unwrap(),
            ),
        ]));
        let graph = build_foundation_graph_to_residue_pooling_graph(&metadata, &tensors).unwrap();

        assert_eq!(graph.inputs().len(), 3);
        assert_eq!(graph.inputs()[0].name, "atom_hidden");
        assert_eq!(graph.inputs()[1].name, "atom_mask");
        assert_eq!(graph.inputs()[2].name, "raw_chemistry");
        assert_eq!(graph.outputs()[0].name, "residue_hidden");
        assert!(graph.has_initializer("chemistry.graph_to_residue.weight"));
        assert!(graph.has_initializer("chemistry.raw_to_residue.weight"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "ReduceSum"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Max"));
    }

    #[test]
    fn residue_embedding_uses_checkpoint_gathers_norm_and_native_mask() {
        let metadata = metadata();
        let sequence = metadata.model.peptide.max_sequence_len;
        let model_dim = metadata.model.peptide.model_dim;
        let tensors = FoundationTensorTable::from_tensors(HashMap::from([
            (
                "sequence.residue_embedding.weight".to_string(),
                Tensor::zeros((21, model_dim), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "sequence.position_embedding.weight".to_string(),
                Tensor::zeros((sequence, model_dim), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "sequence.input_norm.weight".to_string(),
                Tensor::ones(model_dim, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "sequence.input_norm.bias".to_string(),
                Tensor::zeros(model_dim, DType::F32, &Device::Cpu).unwrap(),
            ),
        ]));

        let graph = build_foundation_residue_embedding_graph(&metadata, &tensors).unwrap();

        assert_eq!(graph.inputs().len(), 3);
        assert_eq!(graph.inputs()[1].elem_type, TensorElementType::Uint32);
        assert_eq!(graph.outputs()[0].name, "residue_embeddings");
        assert!(graph.has_initializer("sequence.residue_embedding.weight"));
        assert!(graph.has_initializer("sequence.position_embedding.weight"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Cast"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Gather"));
        assert!(graph
            .nodes()
            .iter()
            .any(|node| node.op_type == "LayerNormalization"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Mul"));
    }

    #[test]
    fn forward_boundary_contract_is_exact_and_uncomposed_until_supported() {
        let mut metadata = metadata();
        metadata.model.specialists.ms2_residual_blend = false;
        metadata.model.specialists.ms2_fragment_tokens = false;
        let manifest = FoundationExportManifest::for_model(&metadata.model);
        let graph = build_foundation_input_graph(&metadata);
        assert_eq!(graph.inputs().len(), 13);
        assert_eq!(
            graph
                .inputs()
                .iter()
                .map(|value| value.name.as_str())
                .collect::<Vec<_>>(),
            manifest.input_names
        );
        assert!(graph.outputs().is_empty());
        assert!(graph.initializers().is_empty());

        let error = build_foundation_forward_graph(
            &metadata,
            &FoundationExportInitializers::with_zero_heads(&metadata.model),
        )
        .unwrap_err();
        assert!(error
            .to_string()
            .contains("Foundation forward composition is blocked"));
        assert!(error.to_string().contains("GraphMessageLayer"));
        assert!(error.to_string().contains("graph-splice API"));
    }

    #[test]
    fn forward_export_keeps_full_chain_blocked_after_ms2_blend_lowering() {
        let mut metadata = metadata();
        metadata.model.specialists.ms2_residual_blend = true;
        metadata.model.specialists.ms2_fragment_tokens = false;

        let error = build_foundation_forward_graph(
            &metadata,
            &FoundationExportInitializers::with_zero_heads(&metadata.model),
        )
        .unwrap_err()
        .to_string();

        assert!(error.contains("Foundation forward composition is blocked"));
        assert!(error.contains("MS2 residual/base-blend"));
        assert!(error.contains("exact checkpoint-backed MS2 variants are not lowered"));
    }

    #[test]
    fn forward_export_reports_fragment_token_blocker_when_enabled() {
        let mut metadata = metadata();
        metadata.model.specialists.ms2_residual_blend = false;
        metadata.model.specialists.ms2_fragment_tokens = true;

        let error = build_foundation_forward_graph(
            &metadata,
            &FoundationExportInitializers::with_zero_heads(&metadata.model),
        )
        .unwrap_err()
        .to_string();

        assert!(error.contains("MS2 fragment-token"));
        assert!(error.contains("exact checkpoint-backed MS2 variants are not lowered"));
    }

    #[test]
    fn ms2_specialist_head_has_post_context_contract_and_native_ops() {
        let metadata = metadata();
        let d = metadata.model.peptide.model_dim;
        let channels = metadata.model.peptide.ms2_fragment_channels;
        let ff_dim = metadata.model.peptide.transformer_ff_dim;
        let mut tensors = HashMap::from([
            (
                "specialists.ms2.fragment_projection.weight".to_string(),
                Tensor::zeros((d, 3 * d), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "specialists.ms2.fragment_projection.bias".to_string(),
                Tensor::zeros(d, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "specialists.ms2.presence.weight".to_string(),
                Tensor::zeros((channels, d), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "specialists.ms2.presence.bias".to_string(),
                Tensor::zeros(channels, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "specialists.ms2.intensity.weight".to_string(),
                Tensor::zeros((channels, d), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "specialists.ms2.intensity.bias".to_string(),
                Tensor::zeros(channels, DType::F32, &Device::Cpu).unwrap(),
            ),
        ]);
        for index in 0..metadata.model.specialists.ms2_fragment_layers {
            for (suffix, shape) in [
                ("attention_norm.weight", vec![d]),
                ("attention_norm.bias", vec![d]),
                ("attention.query.weight", vec![d, d]),
                ("attention.key.weight", vec![d, d]),
                ("attention.value.weight", vec![d, d]),
                ("attention.output.weight", vec![d, d]),
                ("attention.output.bias", vec![d]),
                ("ff_norm.weight", vec![d]),
                ("ff_norm.bias", vec![d]),
                ("ff_in.weight", vec![ff_dim, d]),
                ("ff_in.bias", vec![ff_dim]),
                ("ff_out.weight", vec![d, ff_dim]),
                ("ff_out.bias", vec![d]),
            ] {
                tensors.insert(
                    format!("specialists.ms2.fragment_transformer.{index}.{suffix}"),
                    Tensor::zeros(shape.as_slice(), DType::F32, &Device::Cpu).unwrap(),
                );
            }
        }
        let table = FoundationTensorTable::from_tensors(tensors);
        let graph = build_foundation_ms2_specialist_head_graph(&metadata, &table).unwrap();
        assert_eq!(graph.inputs().len(), 3);
        assert_eq!(graph.inputs()[0].name, "contextual_residue_embeddings");
        assert_eq!(graph.inputs()[1].name, "ms2_embedding");
        assert_eq!(graph.inputs()[2].name, "cleavage_mask");
        let fragment_hidden_name = if metadata.model.specialists.ms2_fragment_layers == 0 {
            "fragment_hidden".to_string()
        } else {
            format!(
                "fragment_transformer_{}",
                metadata.model.specialists.ms2_fragment_layers - 1
            )
        };
        assert_eq!(graph.outputs()[0].name, "factorized_ms2");
        assert_eq!(graph.outputs()[1].name, fragment_hidden_name);
        assert_eq!(graph.outputs()[2].name, "ms2");
        assert!(graph
            .nodes()
            .iter()
            .any(|node| { node.op_type == "Mul" && node.outputs == ["ms2"] }));
        assert!(graph
            .nodes()
            .iter()
            .any(|node| { node.op_type == "Sigmoid" && node.outputs == ["presence"] }));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Sigmoid"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Relu"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Mul"));
    }

    #[test]
    fn ms2_specialist_head_rejects_wrong_checkpoint_shape() {
        let metadata = metadata();
        let d = metadata.model.peptide.model_dim;
        let channels = metadata.model.peptide.ms2_fragment_channels;
        let mut tensors = HashMap::new();
        tensors.insert(
            "specialists.ms2.fragment_projection.weight".to_string(),
            Tensor::zeros((d, 3 * d - 1), DType::F32, &Device::Cpu).unwrap(),
        );
        for (name, shape) in [
            ("fragment_projection.bias", vec![d]),
            ("presence.weight", vec![channels, d]),
            ("presence.bias", vec![channels]),
            ("intensity.weight", vec![channels, d]),
            ("intensity.bias", vec![channels]),
        ] {
            tensors.insert(
                format!("specialists.ms2.{name}"),
                Tensor::zeros(shape, DType::F32, &Device::Cpu).unwrap(),
            );
        }
        let error = build_foundation_ms2_specialist_head_graph(
            &metadata,
            &FoundationTensorTable::from_tensors(tensors),
        )
        .unwrap_err();
        assert!(error.to_string().contains("fragment_projection.weight"));
    }

    #[test]
    fn contextual_task_tokens_preserve_contract_and_checkpoint_context() {
        let metadata = metadata();
        let model_dim = metadata.model.peptide.model_dim;
        let vocab = metadata.model.peptide.instrument_vocab_size;
        let tensors = FoundationTensorTable::from_tensors(HashMap::from([
            (
                "task.embedding".to_string(),
                Tensor::zeros((4, model_dim), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "task.ccs_context".to_string(),
                Tensor::zeros((model_dim, 6), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "task.ccs_context.bias".to_string(),
                Tensor::zeros(model_dim, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "task.ms2_instrument_embedding".to_string(),
                Tensor::zeros((vocab, 32), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "task.ms2_context".to_string(),
                Tensor::zeros((model_dim, 37), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "task.ms2_context.bias".to_string(),
                Tensor::zeros(model_dim, DType::F32, &Device::Cpu).unwrap(),
            ),
        ]));
        let graph = build_foundation_contextual_task_tokens_graph(&metadata, &tensors).unwrap();
        assert_eq!(graph.inputs().len(), 13);
        assert_eq!(graph.outputs()[0].shape.dims.len(), 3);
        assert_eq!(graph.outputs()[0].name, "contextual_task_tokens");
        for name in [
            "task.embedding",
            "task.ccs_context",
            "task.ms2_instrument_embedding",
            "task.ms2_context",
        ] {
            assert!(graph.has_initializer(name));
        }
        assert_eq!(
            graph
                .initializers()
                .iter()
                .find(|initializer| initializer.tensor.name == "task.ms2_instrument_embedding")
                .unwrap()
                .tensor
                .dims,
            vec![vocab as i64, 32]
        );
        assert_eq!(
            graph
                .initializers()
                .iter()
                .find(|initializer| initializer.tensor.name == "task.ms2_context")
                .unwrap()
                .tensor
                .dims,
            vec![model_dim as i64, 37]
        );
        for (name, expected) in [
            ("scale.charge", 6.0f32),
            ("scale.mz", 1000.0f32),
            ("scale.mass", 3000.0f32),
            ("scale.nce", 100.0f32),
        ] {
            let initializer = graph
                .initializers()
                .iter()
                .find(|initializer| initializer.tensor.name == name)
                .unwrap();
            assert_eq!(initializer.tensor.dims, Vec::<i64>::new());
            assert_eq!(
                f32::from_le_bytes(initializer.tensor.raw_data[..4].try_into().unwrap()),
                expected
            );
        }
        assert!(graph.nodes().iter().any(|node| node.op_type == "Gemm"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Div"));
    }

    #[test]
    fn explicit_export_context_delegates_to_forward_hook() {
        let metadata = metadata();
        let initializers = FoundationExportInitializers::with_zero_heads(&metadata.model);
        let context = FoundationExportContext::new(&metadata, &initializers);
        let error = export_foundation_forward_graph(context).unwrap_err();
        assert!(error
            .to_string()
            .contains("Foundation forward composition is blocked"));
    }

    #[test]
    fn explicit_export_context_delegates_to_atom_input_hook() {
        let metadata = metadata();
        let initializers = FoundationExportInitializers::default();
        let context = FoundationExportContext::new(&metadata, &initializers);
        let graph = export_foundation_atom_input_graph(context);

        assert_eq!(graph.name(), "redeem_foundation_forward");
        assert_eq!(graph.inputs().len(), 13);
        assert!(graph.outputs().is_empty());
        assert!(graph.nodes().is_empty());
    }

    #[test]
    fn v3_pair_decomposition_records_shapes_names_and_sequence() {
        let plan = v3_pair_encoder_decomposition();
        assert_eq!(plan.tensors[0], ("atom_hidden", "[B*L,20,64]"));
        assert_eq!(plan.tensors[4], ("pair_state", "[B,L,L,128]"));
        assert_eq!(plan.tensors[5], ("qkv", "[B,4,L,48]"));
        assert_eq!(plan.initializers.len(), 25);
        assert!(plan.initializers.contains(&"chemistry.graph.1.norm.bias"));
        assert!(plan
            .initializers
            .contains(&"interaction.0.attention.pair_bias.3.weight"));
        assert_eq!(plan.layers.len(), 9);
        assert!(plan.layers[4].contains("softmax"));
        assert!(plan.layers[5].contains("left*right"));
    }

    fn graph_layer_tensors(hidden: usize) -> FoundationTensorTable {
        let mut tensors = HashMap::new();
        for name in ["self", "neighbor", "output"] {
            tensors.insert(
                format!("chemistry.graph.0.{name}.weight"),
                Tensor::ones((hidden, hidden), DType::F32, &Device::Cpu).unwrap(),
            );
            tensors.insert(
                format!("chemistry.graph.0.{name}.bias"),
                Tensor::ones(hidden, DType::F32, &Device::Cpu).unwrap(),
            );
        }
        tensors.insert(
            "chemistry.graph.0.norm.weight".to_string(),
            Tensor::ones(hidden, DType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "chemistry.graph.0.norm.bias".to_string(),
            Tensor::zeros(hidden, DType::F32, &Device::Cpu).unwrap(),
        );
        FoundationTensorTable::from_tensors(tensors)
    }

    #[test]
    fn graph_message_emits_real_aggregation_projection_norm_and_mask() {
        let metadata = metadata();
        let hidden = metadata.model.peptide.graph_hidden_dim;
        let graph =
            build_foundation_graph_message_graph(&metadata, &graph_layer_tensors(hidden), 0)
                .unwrap();

        assert_eq!(graph.inputs().len(), 3);
        assert_eq!(graph.inputs()[0].shape.dims.len(), 3);
        assert_eq!(graph.inputs()[1].shape.dims.len(), 3);
        assert_eq!(graph.inputs()[2].shape.dims.len(), 2);
        assert_eq!(graph.outputs()[0].name, "masked_atom_hidden");
        assert_eq!(graph.outputs()[0].shape.dims.len(), 3);
        assert_eq!(
            graph
                .nodes()
                .iter()
                .map(|node| node.op_type.as_str())
                .collect::<Vec<_>>(),
            [
                "ReduceSum",
                "Max",
                "Div",
                "MatMul",
                "Reshape",
                "Gemm",
                "Reshape",
                "Reshape",
                "Gemm",
                "Reshape",
                "Add",
                "Relu",
                "Reshape",
                "Gemm",
                "Reshape",
                "Add",
                "LayerNormalization",
                "Unsqueeze",
                "Mul"
            ]
        );
        assert!(graph.has_initializer("graph.0.self.weight"));
        assert!(graph.has_initializer("graph.0.norm.bias"));
    }

    #[test]
    fn graph_message_rejects_mismatched_checkpoint_shape() {
        let metadata = metadata();
        let hidden = metadata.model.peptide.graph_hidden_dim;
        let mut tensors = graph_layer_tensors(hidden);
        tensors.tensors_mut().insert(
            "chemistry.graph.0.neighbor.weight".to_string(),
            Tensor::zeros((hidden, hidden - 1), DType::F32, &Device::Cpu).unwrap(),
        );
        let error = build_foundation_graph_message_graph(&metadata, &tensors, 0).unwrap_err();
        assert!(error.to_string().contains("neighbor.weight"));
        assert!(error.to_string().contains("expected"));
    }

    #[test]
    fn pair_interaction_graph_contract_uses_zero_checkpoint_tensors() {
        let metadata = metadata();
        let model_dim = metadata.model.peptide.model_dim;
        let pair_ff_dim = FOUNDATION_PAIR_FF_DIM;
        let residue_ff_dim = metadata.model.peptide.transformer_ff_dim;
        let mut tensors = HashMap::new();
        let specs = [
            ("residue_attention_norm.weight", vec![model_dim]),
            ("residue_attention_norm.bias", vec![model_dim]),
            ("pair_attention_norm.weight", vec![128]),
            ("pair_attention_norm.bias", vec![128]),
            ("attention.query.weight", vec![model_dim, model_dim]),
            ("attention.key.weight", vec![model_dim, model_dim]),
            ("attention.value.weight", vec![model_dim, model_dim]),
            ("attention.output.weight", vec![model_dim, model_dim]),
            ("attention.output.bias", vec![model_dim]),
            ("attention.pair_bias.0.weight", vec![1, 128]),
            ("attention.pair_bias.1.weight", vec![1, 128]),
            ("attention.pair_bias.2.weight", vec![1, 128]),
            ("attention.pair_bias.3.weight", vec![1, 128]),
            ("residue_to_pair_norm.weight", vec![model_dim]),
            ("residue_to_pair_norm.bias", vec![model_dim]),
            ("pair_update_left.weight", vec![128, model_dim]),
            ("pair_update_left.bias", vec![128]),
            ("pair_update_right.weight", vec![128, model_dim]),
            ("pair_update_right.bias", vec![128]),
            ("pair_update_out.weight", vec![128, 128]),
            ("pair_update_out.bias", vec![128]),
            ("pair_transition_norm.weight", vec![128]),
            ("pair_transition_norm.bias", vec![128]),
            ("pair_transition_in.weight", vec![pair_ff_dim, 128]),
            ("pair_transition_in.bias", vec![pair_ff_dim]),
            ("pair_transition_out.weight", vec![128, pair_ff_dim]),
            ("pair_transition_out.bias", vec![128]),
            ("residue_transition_norm.weight", vec![model_dim]),
            ("residue_transition_norm.bias", vec![model_dim]),
            (
                "residue_transition_in.weight",
                vec![residue_ff_dim, model_dim],
            ),
            ("residue_transition_in.bias", vec![residue_ff_dim]),
            (
                "residue_transition_out.weight",
                vec![model_dim, residue_ff_dim],
            ),
            ("residue_transition_out.bias", vec![model_dim]),
        ];
        for (suffix, shape) in specs {
            tensors.insert(
                format!("interaction.0.{suffix}"),
                Tensor::zeros(shape.as_slice(), DType::F32, &Device::Cpu).unwrap(),
            );
            tensors.insert(
                format!("interaction.1.{suffix}"),
                Tensor::ones(shape.as_slice(), DType::F32, &Device::Cpu).unwrap(),
            );
        }
        for head in 4..metadata.model.peptide.num_attention_heads {
            for index in 0..2 {
                tensors.insert(
                    format!("interaction.{index}.attention.pair_bias.{head}.weight"),
                    Tensor::zeros((1, 128), DType::F32, &Device::Cpu).unwrap(),
                );
            }
        }
        let table = FoundationTensorTable::from_tensors(tensors);
        let graph = build_foundation_pair_interaction_graph(&metadata, &table).unwrap();
        let graph_1 = build_foundation_pair_interaction_1_graph(&metadata, &table).unwrap();
        assert_eq!(graph.outputs().len(), 2);
        assert!(!graph.nodes().iter().any(|node| node.op_type == "Dropout"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Gemm"));
        for node in graph.nodes().iter().filter(|node| node.op_type == "Gemm") {
            let index = graph
                .nodes()
                .iter()
                .position(|candidate| candidate.outputs == node.inputs[0..1])
                .unwrap_or(0);
            assert!(index > 0 || node.inputs[0].contains("flat"));
        }
        assert!(graph.nodes().iter().any(|node| {
            node.outputs
                .iter()
                .any(|name| name == "residue_transition_masked")
        }));
        assert!(graph_1
            .initializers()
            .iter()
            .any(|initializer| initializer.tensor.name == "interaction.1.attention.query.weight"));
        assert!(!graph_1
            .initializers()
            .iter()
            .any(|initializer| initializer.tensor.name.contains("interaction.0.")));
        assert!(graph_1.nodes().iter().any(|node| {
            node.outputs
                .iter()
                .any(|name| name == "pair_transition_masked")
        }));
    }

    #[test]
    fn pair_interaction_chain_contract_composes_masks_and_checkpoint_names() {
        let mut metadata = metadata();
        metadata.model.peptide.transformer_layers = FOUNDATION_EXPORT_INTERACTION_LAYERS;
        let model_dim = metadata.model.peptide.model_dim;
        let pair_ff_dim = FOUNDATION_PAIR_FF_DIM;
        let residue_ff_dim = metadata.model.peptide.transformer_ff_dim;
        let atom_features = metadata.model.peptide.atom_feature_dim;
        let mut tensors = HashMap::new();
        for (name, shape) in [
            ("pair.init_left.weight", vec![128, model_dim]),
            ("pair.init_left.bias", vec![128]),
            ("pair.init_right.weight", vec![128, model_dim]),
            ("pair.init_right.bias", vec![128]),
            ("pair.chemistry_left.weight", vec![128, atom_features]),
            ("pair.chemistry_left.bias", vec![128]),
            ("pair.chemistry_right.weight", vec![128, atom_features]),
            ("pair.chemistry_right.bias", vec![128]),
            ("pair.relative_projection.weight", vec![128, 6]),
            ("pair.relative_projection.bias", vec![128]),
            ("pair.input_norm.weight", vec![128]),
            ("pair.input_norm.bias", vec![128]),
        ] {
            tensors.insert(
                name.to_string(),
                Tensor::zeros(shape.as_slice(), DType::F32, &Device::Cpu).unwrap(),
            );
        }
        for index in 0..2 {
            for (suffix, shape) in [
                ("residue_attention_norm.weight", vec![model_dim]),
                ("residue_attention_norm.bias", vec![model_dim]),
                ("pair_attention_norm.weight", vec![128]),
                ("pair_attention_norm.bias", vec![128]),
                ("attention.query.weight", vec![model_dim, model_dim]),
                ("attention.key.weight", vec![model_dim, model_dim]),
                ("attention.value.weight", vec![model_dim, model_dim]),
                ("attention.output.weight", vec![model_dim, model_dim]),
                ("attention.output.bias", vec![model_dim]),
                ("attention.pair_bias.0.weight", vec![1, 128]),
                ("attention.pair_bias.1.weight", vec![1, 128]),
                ("attention.pair_bias.2.weight", vec![1, 128]),
                ("attention.pair_bias.3.weight", vec![1, 128]),
                ("residue_to_pair_norm.weight", vec![model_dim]),
                ("residue_to_pair_norm.bias", vec![model_dim]),
                ("pair_update_left.weight", vec![128, model_dim]),
                ("pair_update_left.bias", vec![128]),
                ("pair_update_right.weight", vec![128, model_dim]),
                ("pair_update_right.bias", vec![128]),
                ("pair_update_out.weight", vec![128, 128]),
                ("pair_update_out.bias", vec![128]),
                ("pair_transition_norm.weight", vec![128]),
                ("pair_transition_norm.bias", vec![128]),
                ("pair_transition_in.weight", vec![pair_ff_dim, 128]),
                ("pair_transition_in.bias", vec![pair_ff_dim]),
                ("pair_transition_out.weight", vec![128, pair_ff_dim]),
                ("pair_transition_out.bias", vec![128]),
                ("residue_transition_norm.weight", vec![model_dim]),
                ("residue_transition_norm.bias", vec![model_dim]),
                (
                    "residue_transition_in.weight",
                    vec![residue_ff_dim, model_dim],
                ),
                ("residue_transition_in.bias", vec![residue_ff_dim]),
                (
                    "residue_transition_out.weight",
                    vec![model_dim, residue_ff_dim],
                ),
                ("residue_transition_out.bias", vec![model_dim]),
            ] {
                tensors.insert(
                    format!("interaction.{index}.{suffix}"),
                    Tensor::zeros(shape.as_slice(), DType::F32, &Device::Cpu).unwrap(),
                );
            }
            for head in 4..metadata.model.peptide.num_attention_heads {
                tensors.insert(
                    format!("interaction.{index}.attention.pair_bias.{head}.weight"),
                    Tensor::zeros((1, 128), DType::F32, &Device::Cpu).unwrap(),
                );
            }
        }
        tensors.insert(
            "output.residue_norm.weight".to_string(),
            Tensor::ones(model_dim, DType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "output.residue_norm.bias".to_string(),
            Tensor::zeros(model_dim, DType::F32, &Device::Cpu).unwrap(),
        );
        let rt_hidden = metadata.model.specialists.mlp_hidden_dim;
        let rt_bottleneck = metadata.model.specialists.mlp_bottleneck_dim;
        for (name, shape) in [
            (
                "specialists.rt.hidden.weight",
                vec![rt_hidden, 2 * model_dim + 6],
            ),
            ("specialists.rt.hidden.bias", vec![rt_hidden]),
            (
                "specialists.rt.bottleneck.weight",
                vec![rt_bottleneck, rt_hidden],
            ),
            ("specialists.rt.bottleneck.bias", vec![rt_bottleneck]),
            ("specialists.rt.output.weight", vec![1, rt_bottleneck]),
            ("specialists.rt.output.bias", vec![1]),
        ] {
            tensors.insert(
                name.to_string(),
                Tensor::zeros(shape.as_slice(), DType::F32, &Device::Cpu).unwrap(),
            );
        }
        let table = FoundationTensorTable::from_tensors(tensors);
        let graph = build_foundation_pair_interaction_chain_graph(&metadata, &table).unwrap();
        assert_eq!(
            graph
                .inputs()
                .iter()
                .map(|value| value.name.as_str())
                .collect::<Vec<_>>(),
            [
                "contextual_task_tokens",
                "residue_embeddings",
                "relative_pair_chemistry",
                "relative_pair_features",
                "token_mask",
                "pair_mask",
            ]
        );
        assert_eq!(
            graph
                .outputs()
                .iter()
                .map(|value| value.name.as_str())
                .collect::<Vec<_>>(),
            ["residue_hidden", "pair_state"]
        );
        assert!(graph
            .nodes()
            .iter()
            .any(|node| node.op_type == "Concat" && node.outputs == ["pair_hidden"]));
        assert!(graph.nodes().iter().any(|node| node
            .inputs
            .contains(&"interaction.0.attention.query.weight".to_string())));
        assert!(graph.nodes().iter().any(|node| node
            .inputs
            .contains(&"interaction.1.attention.query.weight".to_string())));
        assert!(graph.nodes().iter().any(|node| {
            node.op_type == "Unsqueeze" && node.inputs.contains(&"token_mask".to_string())
        }));
        let post_encoder = build_foundation_post_encoder_graph(&metadata, &table).unwrap();
        assert_eq!(
            post_encoder
                .outputs()
                .iter()
                .map(|value| value.name.as_str())
                .collect::<Vec<_>>(),
            ["normalized_hidden", "pair_state"]
        );
        assert_eq!(post_encoder.outputs()[0].shape.dims.len(), 3);
        assert_eq!(post_encoder.outputs()[1].shape.dims.len(), 4);
        assert!(post_encoder.has_initializer("output.residue_norm.weight"));

        let composed = build_foundation_rt_composed_graph(&metadata, &table).unwrap();
        assert_eq!(
            composed
                .inputs()
                .iter()
                .map(|value| value.name.as_str())
                .collect::<Vec<_>>(),
            [
                "contextual_task_tokens",
                "residue_embeddings",
                "relative_pair_chemistry",
                "relative_pair_features",
                "token_mask",
                "pair_mask",
                "rt_context",
            ]
        );
        assert_eq!(
            composed
                .outputs()
                .iter()
                .map(|value| value.name.as_str())
                .collect::<Vec<_>>(),
            ["rt", "normalized_hidden", "pair_state"]
        );
        assert_eq!(
            composed.outputs()[0].shape.dims,
            vec![Dim::from("batch"), Dim::from(1usize)]
        );
        assert!(composed
            .nodes()
            .iter()
            .any(|node| { node.inputs.contains(&"normalized_hidden".to_string()) }));
        assert!(composed.nodes().iter().any(|node| {
            node.op_type == "Gemm"
                && node
                    .inputs
                    .iter()
                    .any(|input| input.contains("specialists.rt.hidden.weight"))
        }));
        assert!(composed.has_initializer("specialists.rt.output.bias"));
    }

    #[test]
    fn mobility_transformer_graph_contract_uses_exact_namespace_and_shapes() {
        let metadata = metadata();
        let d = metadata.model.peptide.model_dim;
        let ff = metadata.model.peptide.transformer_ff_dim;
        let prefix = "specialists.mobility_ccs.transformer.0";
        let mut tensors = HashMap::new();
        for (suffix, shape) in [
            ("attention_norm.weight", vec![d]),
            ("attention_norm.bias", vec![d]),
            ("attention.query.weight", vec![d, d]),
            ("attention.key.weight", vec![d, d]),
            ("attention.value.weight", vec![d, d]),
            ("attention.output.weight", vec![d, d]),
            ("attention.output.bias", vec![d]),
            ("ff_norm.weight", vec![d]),
            ("ff_norm.bias", vec![d]),
            ("ff_in.weight", vec![ff, d]),
            ("ff_in.bias", vec![ff]),
            ("ff_out.weight", vec![d, ff]),
            ("ff_out.bias", vec![d]),
        ] {
            tensors.insert(
                format!("{prefix}.{suffix}"),
                Tensor::zeros(shape.as_slice(), DType::F32, &Device::Cpu).unwrap(),
            );
        }
        let graph = build_foundation_mobility_transformer_graph(
            &metadata,
            &FoundationTensorTable::from_tensors(tensors),
            0,
        )
        .unwrap();
        assert_eq!(graph.inputs().len(), 2);
        assert_eq!(graph.outputs()[0].name, "masked");
        assert_eq!(graph.outputs()[0].shape.dims.len(), 3);
        assert!(graph.nodes().iter().any(|node| node.op_type == "Softmax"));
        assert!(graph
            .nodes()
            .iter()
            .any(|node| node.op_type == "LayerNormalization"));
        assert!(graph.has_initializer(&format!("{prefix}.attention.query.weight")));
        assert!(graph.has_initializer(&format!("{prefix}.ff_out.bias")));
    }

    #[test]
    fn mobility_transformer_graph_rejects_wrong_checkpoint_shape() {
        let metadata = metadata();
        let d = metadata.model.peptide.model_dim;
        let mut tensors = HashMap::new();
        tensors.insert(
            "specialists.mobility_ccs.transformer.0.attention_norm.weight".to_string(),
            Tensor::zeros(d - 1, DType::F32, &Device::Cpu).unwrap(),
        );
        let error = build_foundation_mobility_transformer_graph(
            &metadata,
            &FoundationTensorTable::from_tensors(tensors),
            0,
        )
        .unwrap_err();
        assert!(error.to_string().contains("attention_norm.weight"));
        assert!(error.to_string().contains("expected"));
    }

    #[test]
    fn output_normalization_graph_contract_uses_native_checkpoint_names_and_mask() {
        let metadata = metadata();
        let dim = metadata.model.peptide.model_dim;
        let tensors = FoundationTensorTable::from_tensors(HashMap::from([
            (
                "output.residue_norm.weight".to_string(),
                Tensor::ones(dim, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "output.residue_norm.bias".to_string(),
                Tensor::zeros(dim, DType::F32, &Device::Cpu).unwrap(),
            ),
        ]));
        let graph = build_foundation_output_normalization_graph(&metadata, &tensors).unwrap();
        assert_eq!(
            graph
                .nodes()
                .iter()
                .map(|node| node.op_type.as_str())
                .collect::<Vec<_>>(),
            ["LayerNormalization", "Unsqueeze", "Mul"]
        );
        assert_eq!(
            graph.nodes()[0].inputs,
            [
                "hidden",
                "output.residue_norm.weight",
                "output.residue_norm.bias"
            ]
        );
        assert_eq!(
            graph.nodes()[2].inputs,
            ["normalized_hidden", "token_mask_expanded"]
        );
        assert!(graph.has_initializer("output.residue_norm.weight"));
        assert!(graph.has_initializer("output.residue_norm.bias"));
        assert_eq!(graph.outputs()[0].name, "output_hidden");
    }

    #[test]
    fn output_normalization_graph_rejects_missing_checkpoint_weights() {
        let error = build_foundation_output_normalization_graph(
            &metadata(),
            &FoundationTensorTable::from_tensors(HashMap::new()),
        )
        .unwrap_err();
        assert!(error.to_string().contains("output.residue_norm.weight"));
    }

    #[test]
    fn specialist_transformer_feed_forward_is_checkpoint_backed_and_masked() {
        let metadata = metadata();
        let d = metadata.model.peptide.model_dim;
        let ff = metadata.model.peptide.transformer_ff_dim;
        let namespace = "specialists.ms2.context_transformer.0";
        let tensors = FoundationTensorTable::from_tensors(HashMap::from([
            (
                format!("{namespace}.ff_norm.weight"),
                Tensor::ones(d, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                format!("{namespace}.ff_norm.bias"),
                Tensor::zeros(d, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                format!("{namespace}.ff_in.weight"),
                Tensor::zeros((ff, d), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                format!("{namespace}.ff_in.bias"),
                Tensor::zeros(ff, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                format!("{namespace}.ff_out.weight"),
                Tensor::zeros((d, ff), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                format!("{namespace}.ff_out.bias"),
                Tensor::zeros(d, DType::F32, &Device::Cpu).unwrap(),
            ),
        ]));
        let graph = build_foundation_transformer_feed_forward_graph(&metadata, &tensors, namespace)
            .unwrap();
        assert_eq!(graph.inputs().len(), 2);
        assert_eq!(graph.outputs()[0].name, "masked_hidden");
        assert!(graph.has_initializer(&format!("{namespace}.ff_in.weight")));
        assert!(graph
            .nodes()
            .iter()
            .any(|node| node.op_type == "LayerNormalization"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Relu"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Mul"));
        // Rank-3 input: projections must be batched MatMul, never rank-2-only Gemm.
        assert!(!graph.nodes().iter().any(|node| node.op_type == "Gemm"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "MatMul"));
    }

    #[test]
    fn ms2_specialist_append_rejects_missing_checkpoint_before_splice() {
        let metadata = metadata();
        let mut graph = OnnxGraph::new("ms2_contract");
        append_ms2_specialist_output(
            &mut graph,
            &metadata,
            &FoundationTensorTable::from_tensors(HashMap::new()),
            HashMap::new(),
            "ms2",
        )
        .unwrap_err();
        assert!(graph.nodes().is_empty());
    }

    #[test]
    fn pair_initialization_composes_task_and_residue_hidden_contract() {
        let metadata = metadata();
        let d = metadata.model.peptide.model_dim;
        let sequence = metadata.model.peptide.max_sequence_len;
        let atom_features = metadata.model.peptide.atom_feature_dim;
        let mut tensors = HashMap::new();
        for (name, shape) in [
            ("pair.init_left.weight", vec![128, d]),
            ("pair.init_left.bias", vec![128]),
            ("pair.init_right.weight", vec![128, d]),
            ("pair.init_right.bias", vec![128]),
            ("pair.chemistry_left.weight", vec![128, atom_features]),
            ("pair.chemistry_left.bias", vec![128]),
            ("pair.chemistry_right.weight", vec![128, atom_features]),
            ("pair.chemistry_right.bias", vec![128]),
            ("pair.relative_projection.weight", vec![128, 6]),
            ("pair.relative_projection.bias", vec![128]),
            ("pair.input_norm.weight", vec![128]),
            ("pair.input_norm.bias", vec![128]),
        ] {
            tensors.insert(
                name.to_string(),
                Tensor::zeros(shape, DType::F32, &Device::Cpu).unwrap(),
            );
        }
        let graph = build_foundation_pair_initialization_graph(
            &metadata,
            &FoundationTensorTable::from_tensors(tensors),
        )
        .unwrap();
        assert_eq!(graph.inputs()[0].name, "contextual_task_tokens");
        assert_eq!(
            graph.inputs()[0].shape.dims,
            vec![Dim::from("batch"), Dim::from(4usize), Dim::from(d)]
        );
        assert_eq!(graph.inputs()[1].name, "residue_embeddings");
        assert_eq!(
            graph.inputs()[1].shape.dims,
            vec![Dim::from("batch"), Dim::from("sequence"), Dim::from(d)]
        );
        assert!(graph
            .nodes()
            .iter()
            .any(|node| node.op_type == "Concat" && node.outputs == ["pair_hidden"]));
        assert_eq!(
            graph.outputs()[0].shape.dims,
            vec![
                Dim::from("batch"),
                Dim::from("tokens"),
                Dim::from("tokens"),
                Dim::from(128usize)
            ]
        );
    }
    #[test]
    fn derived_pair_inputs_contract_has_public_inputs_and_fixed_relative_constant() {
        let metadata = metadata();
        let sequence = metadata.model.peptide.max_sequence_len;
        let tokens = sequence + 4;
        let graph = build_foundation_derived_pair_inputs_graph(&metadata).unwrap();
        assert_eq!(graph.inputs().len(), 13);
        assert_eq!(
            graph
                .outputs()
                .iter()
                .map(|value| value.name.as_str())
                .collect::<Vec<_>>(),
            [
                "token_aligned_chemistry",
                "token_mask",
                "pair_mask",
                "relative_pair_features"
            ]
        );
        assert_eq!(graph.outputs()[0].shape.dims.len(), 3);
        assert_eq!(graph.outputs()[1].shape.dims.len(), 2);
        assert_eq!(graph.outputs()[2].shape.dims.len(), 3);
        assert_eq!(graph.outputs()[3].shape.dims.len(), 4);
        assert!(graph.nodes().iter().any(|node| node.op_type == "Max"));
        assert!(graph
            .nodes()
            .iter()
            .any(|node| node.op_type == "Concat" && node.outputs == ["token_mask"]));
        let constant = graph
            .nodes()
            .iter()
            .find(|node| {
                node.op_type == "Constant" && node.outputs == ["relative_pair_features_full"]
            })
            .expect("relative features are a graph Constant sliced to runtime tokens");
        let Attribute::Tensor { tensor, .. } = &constant.attributes[0] else {
            panic!("relative Constant has tensor value")
        };
        assert_eq!(tensor.dims, vec![1, tokens as i64, tokens as i64, 6]);
        let first = tensor.raw_data[..24]
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(first, vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let offset = ((4 * tokens + 5) * 6) * 4;
        let signed = f32::from_le_bytes(tensor.raw_data[offset..offset + 4].try_into().unwrap());
        assert_eq!(signed, 1.0 / sequence as f32);
        assert!(graph.nodes().iter().any(|node| node.op_type == "ReduceSum"));
        assert!(!graph
            .nodes()
            .iter()
            .any(|node| node.outputs == ["masked_atom_features"]));
    }

    #[test]
    fn specialist_context_bridge_derives_native_scalars_and_cleavage_mask() {
        let metadata = metadata();
        let sequence = metadata.model.peptide.max_sequence_len;
        let graph = build_foundation_specialist_context_graph(&metadata).unwrap();

        assert_eq!(graph.inputs().len(), 13);
        assert_eq!(
            graph
                .outputs()
                .iter()
                .map(|value| value.name.as_str())
                .collect::<Vec<_>>(),
            [
                "rt_context",
                "ccs_context",
                "ms2_scalar_context",
                "cleavage_mask"
            ]
        );
        assert_eq!(
            graph.outputs()[0].shape.dims,
            vec![Dim::from("batch"), Dim::from(6usize)]
        );
        assert_eq!(
            graph.outputs()[3].shape.dims,
            vec![Dim::from("batch"), Dim::from("cleavage")]
        );
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|node| node.op_type == "Div")
                .count(),
            3
        );
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|node| node.op_type == "Slice")
                .count(),
            2
        );
        assert!(graph
            .nodes()
            .iter()
            .any(|node| node.op_type == "Mul" && node.outputs == ["cleavage_mask"]));
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|node| node.op_type == "Identity")
                .count(),
            3
        );
        assert!(graph.has_initializer("context_scale_charge"));
        assert!(graph.has_initializer("context_scale_mz"));
        assert!(graph.has_initializer("context_scale_nce"));
        for (name, expected) in [
            ("context_scale_charge", 6.0f32),
            ("context_scale_mz", 2000.0f32),
            ("context_scale_nce", 50.0f32),
        ] {
            let initializer = graph
                .initializers()
                .iter()
                .find(|initializer| initializer.tensor.name == name)
                .unwrap();
            assert_eq!(initializer.tensor.dims, Vec::<i64>::new());
            assert_eq!(
                f32::from_le_bytes(initializer.tensor.raw_data[..4].try_into().unwrap()),
                expected
            );
        }
    }

    #[test]
    fn native_checkpoint_names_are_normalized_and_export_names_kept() {
        let t = || Tensor::zeros(1, DType::F32, &Device::Cpu).unwrap();
        let table = FoundationTensorTable::from_native_or_export_tensors(HashMap::from([
            (
                "peptide.encoder.chemistry.atom_input.weight".to_string(),
                t(),
            ),
            ("peptide.task.rt.weight".to_string(), t()),
            ("heads.rt.output.weight".to_string(), t()),
        ]));
        assert!(table.tensor("chemistry.atom_input.weight").is_ok());
        assert!(table.tensor("task.rt").is_ok());
        assert!(table.tensor("heads.rt.output.weight").is_ok());
        assert!(table
            .tensor("peptide.encoder.chemistry.atom_input.weight")
            .is_err());
    }

    #[test]
    fn interaction_chain_accepts_configured_depth() {
        let mut metadata = metadata();
        metadata.model.peptide.transformer_layers = 4;
        let error = build_foundation_pair_interaction_chain_graph(
            &metadata,
            &FoundationTensorTable::from_tensors(HashMap::new()),
        )
        .unwrap_err();
        assert!(error
            .to_string()
            .contains("missing Foundation checkpoint tensor"));
    }

    #[test]
    fn ccs_specialist_rejects_length_mass_prior() {
        let mut metadata = metadata();
        metadata.model.specialists.mobility_length_mass = true;
        let error = build_foundation_ccs_specialist_graph(
            &metadata,
            &FoundationTensorTable::from_tensors(HashMap::new()),
        )
        .unwrap_err();
        assert!(error.to_string().contains("mobility_length_mass"));
    }

    #[test]
    fn stable_softplus_lowering_avoids_unbounded_exp() {
        let mut graph = OnnxGraph::new("softplus");
        add_stable_softplus(&mut graph, "t", "x", "y").unwrap();
        let ops: Vec<_> = graph.nodes().iter().map(|n| n.op_type.as_str()).collect();
        assert_eq!(
            ops,
            ["Relu", "Abs", "Mul", "Exp", "Add", "Log", "Div", "Add"]
        );
        assert!(graph.has_initializer("t_softplus_neg_beta"));
    }
}
