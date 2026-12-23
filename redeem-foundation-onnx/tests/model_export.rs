//! Model-level ONNX export tests (moved from redeem-foundation's runtime tests).
use candle_core::{Device, Tensor};
use redeem_foundation::{
    CheckpointMetadata, ExportManifest, Model, ModelConfig, PeptideBackbone,
    TargetNormalizationConfig,
};
use redeem_foundation_onnx::*;
use std::collections::HashMap;

fn deterministic_pair_model(
    charge_invariant_rt: bool,
    normalization: TargetNormalizationConfig,
) -> Model {
    let mut config = ModelConfig::default();
    config.peptide_backbone = PeptideBackbone::ResiduePairTaskTokens;
    config.peptide.max_sequence_len = 16;
    config.peptide.graph_hidden_dim = 32;
    config.peptide.graph_layers = 1;
    config.peptide.model_dim = 64;
    config.peptide.num_attention_heads = 4;
    config.peptide.transformer_ff_dim = 128;
    config.peptide.transformer_layers = 2;
    config.peptide.dropout = 0.0;
    config.peptide.charge_invariant_rt = charge_invariant_rt;
    config.specialists.ms2_context_layers = 1;
    config.specialists.ms2_fragment_layers = 1;
    config.specialists.mobility_layers = 1;
    config.specialists.mlp_hidden_dim = 64;
    config.specialists.mlp_bottleneck_dim = 32;
    config.inverse.max_tokens = 20;
    config.inverse.model_dim = 16;
    config.inverse.num_attention_heads = 2;
    config.inverse.feed_forward_dim = 32;
    config.inverse.spectrum_layers = 1;
    config.inverse.decoder_layers = 1;
    config.inverse.dropout = 0.0;
    let model = Model::new(config, normalization, vec!["unknown".into()], Device::Cpu).unwrap();
    let data = model.varmap().data().lock().unwrap();
    let mut names = data.keys().cloned().collect::<Vec<_>>();
    names.sort();
    for name in names {
        let var = &data[&name];
        let mut state = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
        let values = (0..var.elem_count())
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 33) % 2001) as f32 / 1000.0 * 0.08 - 0.08
            })
            .collect::<Vec<_>>();
        var.set(&Tensor::from_vec(values, var.shape(), var.device()).unwrap())
            .unwrap();
    }
    drop(data);
    model
}

fn compact_v2_config() -> ModelConfig {
    let mut config = ModelConfig::default();
    config.peptide.graph_layers = 3;
    config.peptide.transformer_layers = 4;
    config.specialists.ms2_context_layers = 1;
    config.specialists.ms2_fragment_layers = 1;
    config.specialists.mobility_layers = 1;
    config.inverse.spectrum_layers = 3;
    config.inverse.decoder_layers = 3;
    config
}

fn compact_v3_config() -> ModelConfig {
    let mut config = compact_v2_config();
    config.peptide.graph_layers = 2;
    config.peptide.transformer_layers = 2;
    config
}

fn compact_v4_config() -> ModelConfig {
    let mut config = compact_v3_config();
    config.inverse.model_dim = 128;
    config.inverse.num_attention_heads = 8;
    config.inverse.feed_forward_dim = 512;
    config.inverse.spectrum_layers = 2;
    config.inverse.decoder_layers = 2;
    config
}

fn standardized_export_normalization() -> TargetNormalizationConfig {
    let mut normalization = TargetNormalizationConfig::default();
    for (target, mean, sd) in [
        (&mut normalization.rt, 50.0, 20.0),
        (&mut normalization.ccs, 450.0, 100.0),
    ] {
        target.strategy =
            redeem_foundation::normalization::RegressionNormalizationStrategy::TrainStandardize;
        target.mean = Some(mean);
        target.standard_deviation = Some(sd);
        target.label_count = 1;
    }
    normalization
}
#[test]
fn charge_invariant_export_isolates_rt_from_context_inputs() {
    let legacy = deterministic_pair_model(false, standardized_export_normalization());
    assert!(
        !legacy
            .export_manifest()
            .unwrap()
            .rt_precursor_context_invariant
    );
    let legacy = export_forward_onnx_from_weights(&legacy).unwrap();
    assert!(!legacy.has_initializer("context_isolation_bias"));
    assert!(!legacy
        .nodes()
        .iter()
        .any(|node| node.op_type == "ConstantOfShape"));

    let model = deterministic_pair_model(true, standardized_export_normalization());
    assert!(
        model
            .export_manifest()
            .unwrap()
            .rt_precursor_context_invariant
    );
    let graph = export_forward_onnx_from_weights(&model).unwrap();
    assert_eq!(graph.outputs().len(), 3);
    assert!(graph.has_initializer("context_isolation_bias"));
    let interaction_bias_uses = graph
        .nodes()
        .iter()
        .filter(|node| {
            node.inputs
                .iter()
                .any(|input| input == "context_isolation_bias")
        })
        .count();
    // The composed export embeds the encoder once per output path (RT backbone, CCS, MS2);
    // every interaction attention in every copy must apply the isolation bias.
    let attention_logits = graph
        .nodes()
        .iter()
        .filter(|node| node.name.contains(".masked_attention_logits"))
        .count();
    assert!(interaction_bias_uses > 0);
    assert_eq!(
        interaction_bias_uses, attention_logits,
        "every interaction block must apply the isolation bias"
    );
    assert_eq!(
        interaction_bias_uses % model.config().peptide.transformer_layers,
        0
    );
    // The token axis is dynamic, so each block crops the max-length bias to the runtime
    // token count before adding it (a fixed [T,T] bias cannot broadcast to short batches).
    let cropped_bias_uses = graph
        .nodes()
        .iter()
        .filter(|node| node.name.contains(".masked_attention_logits"))
        .filter(|node| {
            node.inputs
                .iter()
                .any(|input| input.ends_with("context_isolation_bias_runtime"))
        })
        .count();
    assert_eq!(cropped_bias_uses, attention_logits);
    assert!(graph
        .nodes()
        .iter()
        .any(|node| node.op_type == "ConstantOfShape"));
}

/// Write the charge-invariant ONNX artifacts for the external ONNX Runtime check
/// (`scripts/verify_foundation_charge_invariant_onnx.py`). The native inputs/outputs come from
/// `redeem-foundation`'s `dump_charge_invariant_native_for_ort` into the same directory.
#[test]
#[ignore = "set REDEEM_CHARGE_INVARIANT_ORT_DIR, then run the ORT verification script"]
fn dump_charge_invariant_onnx_for_ort() {
    let root = std::path::PathBuf::from(
        std::env::var("REDEEM_CHARGE_INVARIANT_ORT_DIR").expect("output directory"),
    );
    for (label, invariant) in [("invariant", true), ("legacy", false)] {
        let dir = root.join(label);
        std::fs::create_dir_all(&dir).unwrap();
        let model = deterministic_pair_model(invariant, standardized_export_normalization());
        save_forward_onnx_from_weights(&model, dir.join("model.onnx")).unwrap();
    }
}

/// Regression gate for ONNX refactors: the serialized forward graph of a model with
/// deterministic weights must stay byte-identical. Update the constant only for an
/// intentional graph change.
#[test]
fn forward_export_bytes_are_stable() {
    let model = Model::new(
        compact_v4_config(),
        standardized_export_normalization(),
        vec!["unknown".into()],
        Device::Cpu,
    )
    .unwrap();
    {
        let data = model.varmap().data().lock().unwrap();
        let mut names: Vec<_> = data.keys().cloned().collect();
        names.sort();
        let mut rng = redeem_foundation::rng::SplitMix64(7);
        for name in names {
            let var = &data[&name];
            let n = var.elem_count();
            let values: Vec<f32> = (0..n).map(|_| (rng.unit() as f32 - 0.5) * 0.2).collect();
            var.set(&Tensor::from_vec(values, var.shape(), &Device::Cpu).unwrap())
                .unwrap();
        }
    }
    let graph = export_forward_onnx_from_weights(&model).unwrap();
    let bytes = graph.to_embedded_bytes(&redeem_onnx::ExportOptions::default());
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
    });
    assert_eq!(
        (bytes.len(), format!("{hash:016x}")),
        (41_474_329, String::from("c8d039c1d8b99b7d")),
        "exported ONNX bytes changed"
    );
}

#[test]
fn model_owned_export_manifest_matches_model_configuration() {
    let config = compact_v4_config();
    let unresolved = Model::new(
        config.clone(),
        TargetNormalizationConfig::default(),
        vec!["unknown".into()],
        Device::Cpu,
    )
    .unwrap();
    assert!(unresolved.export_manifest().is_err());
    assert!(export_forward_onnx_from_weights(&unresolved).is_err());
    let model = Model::new(
        config.clone(),
        standardized_export_normalization(),
        vec!["unknown".into()],
        Device::Cpu,
    )
    .unwrap();
    let manifest = model.export_manifest().unwrap();
    let recorded = manifest.target_normalization.unwrap();
    assert_eq!(recorded.rt.mean, 50.0);
    assert_eq!(recorded.ccs.standard_deviation, 100.0);
    assert_eq!(manifest.regression_output_space, "train-standardized");

    assert_eq!(manifest.sequence_length, config.peptide.max_sequence_len);
    assert_eq!(
        manifest.instrument_vocabulary_size,
        config.peptide.instrument_vocab_size
    );
    assert_eq!(manifest.output_names, ["rt", "ccs", "ms2"]);
}

#[test]
fn model_owned_export_rejects_uncomposed_forward_graph_without_placeholders() {
    let config = compact_v4_config();
    let model = Model::new(
        config.clone(),
        TargetNormalizationConfig::default(),
        vec!["unknown".into()],
        Device::Cpu,
    )
    .unwrap();
    let error =
        export_forward_onnx(&model, &ExportInitializers::with_zero_heads(&config)).unwrap_err();

    assert!(error
        .to_string()
        .contains("Foundation forward composition is blocked"));
}

#[test]
fn model_owned_weight_export_builds_rt_ccs_ms2_graph() {
    let config = compact_v4_config();
    let model = Model::new(
        config,
        standardized_export_normalization(),
        vec!["unknown".into()],
        Device::Cpu,
    )
    .unwrap();
    let graph = export_forward_onnx_from_weights(&model)
        .expect("model-owned checkpoint tensors should build the full graph");

    assert_eq!(
        graph
            .inputs()
            .iter()
            .map(|input| input.name.as_str())
            .collect::<Vec<_>>(),
        model
            .export_manifest()
            .unwrap()
            .input_names
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        graph
            .outputs()
            .iter()
            .map(|output| output.name.as_str())
            .collect::<Vec<_>>(),
        ["rt", "ccs", "ms2"]
    );
    assert!(graph.nodes().iter().any(|node| node.op_type == "Gemm"));
    assert!(graph
        .nodes()
        .iter()
        .any(|node| node.op_type == "LayerNormalization"));
    assert!(graph.has_initializer("chemistry.atom_input.weight"));
    assert!(graph.has_initializer("specialists.rt.output.weight"));
    assert!(graph.has_initializer("specialists.mobility_ccs.output.weight"));
    assert!(graph.has_initializer("specialists.ms2.presence.weight"));

    let model_proto = graph.to_model_proto(&redeem_onnx::ExportOptions::default());
    let graph_proto = model_proto
        .graph
        .expect("serialized ONNX model should contain a graph");
    assert_eq!(graph_proto.input.len(), 13);
    assert_eq!(graph_proto.output.len(), 3);
    assert!(!graph_proto.node.is_empty());
    assert!(!graph_proto.initializer.is_empty());

    let artifact_path = std::env::temp_dir().join(format!(
        "redeem-foundation-forward-{}.onnx",
        std::process::id()
    ));
    save_forward_onnx_from_weights(&model, &artifact_path)
        .expect("model-owned graph should save as an ONNX artifact");
    let artifact_size = std::fs::metadata(&artifact_path)
        .expect("saved ONNX artifact should exist")
        .len();
    assert!(artifact_size > 0);
    std::fs::remove_file(artifact_path).expect("test artifact cleanup should succeed");
}

#[test]
fn encoder_graph_hook_is_model_owned_and_fails_closed_without_mutation() {
    let config = compact_v4_config();
    let model = Model::new(
        config.clone(),
        TargetNormalizationConfig::default(),
        vec!["unknown".into()],
        Device::Cpu,
    )
    .unwrap();
    let metadata = CheckpointMetadata::new(
        config.clone(),
        TargetNormalizationConfig::default(),
        vec!["unknown".into()],
    );
    let initializers = ExportInitializers::default();
    let context = ExportContext::new(&metadata, &initializers);
    let mut graph = context.build_atom_input_graph();
    let expected_inputs = ExportManifest::for_model(model.config()).input_names;
    assert_eq!(
        graph
            .inputs()
            .iter()
            .map(|input| input.name.as_str())
            .collect::<Vec<_>>(),
        expected_inputs
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
    );
    assert_eq!(graph.inputs().len(), 13);
    let input_count = graph.inputs().len();
    let node_count = graph.nodes().len();

    let tensors = TensorTable::from_tensors(HashMap::new());
    let error = emit_encoder_onnx(&model, &mut graph, &context, &tensors).unwrap_err();

    assert!(error
        .to_string()
        .contains("missing Foundation encoder checkpoint namespace"));
    assert_eq!(graph.inputs().len(), input_count);
    assert_eq!(graph.nodes().len(), node_count);
    assert!(graph.initializers().is_empty());
}
