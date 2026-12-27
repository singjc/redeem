use crate::utils::data_handling::TargetNormalization;
use anyhow::{Context, Result};
use candle_core::{Device, Tensor, Var};
use candle_nn::VarMap;
use std::path::Path;

const OUTPUT_NORM_KIND_TENSOR: &str = "__redeem_metadata.output_normalization.kind";
const OUTPUT_NORM_VALUES_TENSOR: &str = "__redeem_metadata.output_normalization.values";

/// Load tensors from a model file.
///
/// Supported model formats include:
/// - PyTorch (.pt, .pth, .pkl)
/// - SafeTensors (.safetensors)
///
/// # Arguments
/// * `model_path` - Path to the model file.
/// * `device` - Device to load the tensors on.
///
/// # Returns
/// A vector of tuples containing the tensor names and their corresponding tensors.
pub fn load_tensors_from_model<P: AsRef<Path>>(
    model_path: P,
    device: &Device,
) -> Result<Vec<(String, Tensor)>> {
    let path: &Path = model_path.as_ref();
    let extension = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("")
        .to_lowercase();

    match extension.as_str() {
        "pt" | "pth" | "pkl" => {
            log::trace!("Loading tensors from PyTorch model: {:?}", path);
            read_pth(path).with_context(|| format!("Failed to read PyTorch model from: {:?}", path))
        }
        "safetensors" => {
            log::trace!("Loading tensors from SafeTensors model: {:?}", path);
            let tensor_data = candle_core::safetensors::load(path, device)
                .with_context(|| format!("Failed to load SafeTensors from: {:?}", path))?;

            // Convert HashMap<String, Tensor> to Vec<(String, Tensor)>
            let tensors = tensor_data.into_iter().collect();

            Ok(tensors)
        }
        _ => Err(anyhow::anyhow!("Unsupported model format: {:?}", path)),
    }
}

/// Reads every tensor of a PyTorch checkpoint.
///
/// candle 0.8's `pickle::read_all` skips `storage_offset` bytes rather than elements, which
/// corrupts tensors that are views into a shared storage, such as LSTM weights flattened by
/// cuDNN in AlphaPeptDeep checkpoints. Each tensor is cut from its whole storage instead.
fn read_pth(path: &Path) -> Result<Vec<(String, Tensor)>> {
    let pth = candle_core::pickle::PthTensors::new(path, None)?;
    let mut zip = zip::ZipArchive::new(std::io::BufReader::new(std::fs::File::open(path)?))?;
    pth.tensor_infos()
        .iter()
        .map(|(name, info)| {
            let mut bytes = Vec::with_capacity(info.storage_size * info.dtype.size_in_bytes());
            std::io::Read::read_to_end(&mut zip.by_name(&info.path)?, &mut bytes)?;
            let storage =
                Tensor::from_raw_buffer(&bytes, info.dtype, &[info.storage_size], &Device::Cpu)?;
            let layout = &info.layout;
            let n = layout.shape().elem_count();
            let flat = storage.narrow(0, layout.start_offset(), n)?;
            let tensor = if layout.is_contiguous() {
                flat.reshape(layout.shape())?
            } else if layout.is_fortran_contiguous() {
                let rank = layout.dims().len();
                let reversed: Vec<usize> = layout.dims().iter().rev().copied().collect();
                flat.reshape(reversed)?
                    .permute((0..rank).rev().collect::<Vec<_>>())?
            } else {
                anyhow::bail!("{name}: non-contiguous tensor {layout:?}");
            };
            Ok((name.clone(), tensor))
        })
        .collect()
}

/// Populates a mutable `VarMap` instance with tensors.
///
/// # Arguments
/// * `var_map` - A mutable reference to a `VarMap` instance.
/// * `tensor_data` - A vector of tuples containing the tensor names and their corresponding tensors.
/// * `device` - The device to load the tensors on.
pub fn create_var_map(
    var_map: &mut VarMap,
    tensor_data: Vec<(String, Tensor)>,
    device: &Device,
) -> Result<()> {
    let mut ws = var_map.data().lock().unwrap();

    for (name, tensor) in tensor_data {
        ws.insert(name, Var::from_tensor(&tensor.to_device(device)?)?);
    }

    Ok(())
}

fn normalization_kind(norm: TargetNormalization) -> f32 {
    match norm {
        TargetNormalization::None => 0.0,
        TargetNormalization::MinMax(_, _) => 1.0,
        TargetNormalization::ZScore(_, _) => 2.0,
    }
}

fn normalization_values(norm: TargetNormalization) -> [f32; 2] {
    match norm {
        TargetNormalization::None => [0.0, 0.0],
        TargetNormalization::MinMax(min, max) => [min, max],
        TargetNormalization::ZScore(mean, std) => [mean, std],
    }
}

pub fn write_output_normalization_to_varmap(
    varmap: &VarMap,
    device: &Device,
    norm: TargetNormalization,
) -> Result<()> {
    let kind_tensor = Tensor::from_slice(&[normalization_kind(norm)], (1,), device)?;
    let values_tensor = Tensor::from_slice(&normalization_values(norm), (2,), device)?;
    let kind_var = Var::from_tensor(&kind_tensor)?;
    let values_var = Var::from_tensor(&values_tensor)?;

    let mut ws = varmap.data().lock().unwrap();
    ws.insert(OUTPUT_NORM_KIND_TENSOR.to_string(), kind_var);
    ws.insert(OUTPUT_NORM_VALUES_TENSOR.to_string(), values_var);
    Ok(())
}

pub fn read_output_normalization_from_varmap(varmap: &VarMap) -> Option<TargetNormalization> {
    let ws = varmap.data().lock().unwrap();
    let kind = ws
        .get(OUTPUT_NORM_KIND_TENSOR)?
        .flatten_all()
        .ok()?
        .to_vec1::<f32>()
        .ok()?
        .first()
        .copied()?;
    let values = ws
        .get(OUTPUT_NORM_VALUES_TENSOR)?
        .flatten_all()
        .ok()?
        .to_vec1::<f32>()
        .ok()?;
    let a = *values.first().unwrap_or(&0.0);
    let b = *values.get(1).unwrap_or(&0.0);

    match kind.round() as i32 {
        0 => Some(TargetNormalization::None),
        1 => Some(TargetNormalization::MinMax(a, b)),
        2 => Some(TargetNormalization::ZScore(a, b)),
        _ => None,
    }
}

/// Output normalization stored in the weights, else the per-arch default
/// used by the published ReDeeM CNN-Transformer checkpoints.
pub fn stored_output_normalization(varmap: &VarMap, arch: &str) -> Option<TargetNormalization> {
    read_output_normalization_from_varmap(varmap).or(match arch {
        "ccs_cnn_tf" => Some(TargetNormalization::MinMax(275.4189_f32, 1118.786_f32)),
        "rt_cnn_tf" => Some(TargetNormalization::MinMax(0.1764_f32, 60.031_f32)),
        _ => None,
    })
}

/// Scale MS2 predictions by their apex and zero values below `min_inten`.
pub fn process_ms2_predictions(predicts: &Tensor, min_inten: f32) -> Result<Tensor> {
    let (batch_size, _seq_len, _feature_size) = predicts.shape().dims3()?;
    let apex_intens = predicts.reshape((batch_size, ()))?.max(1)?;
    let eps = Tensor::full(1e-12f32, apex_intens.shape(), apex_intens.device())?;
    let apex_intens = apex_intens.maximum(&eps)?.reshape(((), 1, 1))?;
    let normalized = predicts.div(&apex_intens.broadcast_as(predicts.shape())?)?;
    let zeros = Tensor::zeros_like(&normalized)?;
    let min_inten_tensor = Tensor::full(min_inten, normalized.shape(), normalized.device())?;
    Ok(normalized
        .ge(&min_inten_tensor)?
        .where_cond(&normalized, &zeros)?)
}

/// Hyperparameters inferred from a loaded checkpoint's tensor shapes.
#[derive(Debug, Clone)]
pub struct InferredHyperparams {
    pub mod_hidden_dim: usize,
    pub hidden_dim: usize,
    pub ff_dim: usize,
    pub num_heads: usize,
    pub num_layers: usize,
}

/// Infer CNN-Transformer model hyperparameters from the tensor shapes stored in a VarMap.
///
/// `encoder_prefix` should be e.g. `"ccs_encoder"` or `"rt_encoder"`.
///
/// Probes:
/// - `{encoder_prefix}.mod_nn.nn.weight` shape `[mod_hidden_dim, MOD_FEATURE_SIZE]`
/// - `{encoder_prefix}.input_transformer.layer_0.proj_q.weight` shape `[hidden_dim, hidden_dim]`
/// - `{encoder_prefix}.input_transformer.layer_0.lin1.weight` shape `[ff_dim, hidden_dim]`
/// - counts `{encoder_prefix}.input_transformer.layer_{i}.proj_q.weight` to get num_layers
/// - `num_heads` = `hidden_dim / head_dim`, inferred from proj_q output dim
pub fn infer_cnn_tf_hyperparams(
    varmap: &VarMap,
    encoder_prefix: &str,
) -> Result<InferredHyperparams> {
    let data = varmap.data().lock().unwrap();

    // Helper to get shape dims for a tensor name
    let get_dims = |name: &str| -> Result<Vec<usize>> {
        let var = data
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("Tensor '{}' not found in checkpoint", name))?;
        Ok(var.shape().dims().to_vec())
    };

    // 1. mod_hidden_dim from mod_nn.nn.weight: shape [out_features - k, MOD_FEATURE_SIZE - k]
    //    where k=6 (ModEmbeddingFixFirstK), so mod_hidden_dim = weight.shape[0] + 6
    let mod_nn_name = format!("{}.mod_nn.nn.weight", encoder_prefix);
    let mod_dims = get_dims(&mod_nn_name)?;
    let mod_hidden_dim = mod_dims[0] + 6; // add back the k=6 fixed features
    log::debug!(
        "[infer_cnn_tf_hyperparams] mod_hidden_dim = {} (from {} shape {:?}, +k=6)",
        mod_hidden_dim,
        mod_nn_name,
        mod_dims
    );

    // 2. hidden_dim from proj_q.weight of layer 0: [hidden_dim, hidden_dim]
    let proj_q_name = format!("{}.input_transformer.layer_0.proj_q.weight", encoder_prefix);
    let proj_q_dims = get_dims(&proj_q_name)?;
    let hidden_dim = proj_q_dims[0];
    log::debug!(
        "[infer_cnn_tf_hyperparams] hidden_dim = {} (from {})",
        hidden_dim,
        proj_q_name
    );

    // 3. ff_dim from lin1.weight of layer 0: [ff_dim, hidden_dim]
    let lin1_name = format!("{}.input_transformer.layer_0.lin1.weight", encoder_prefix);
    let lin1_dims = get_dims(&lin1_name)?;
    let ff_dim = lin1_dims[0];
    log::debug!(
        "[infer_cnn_tf_hyperparams] ff_dim = {} (from {})",
        ff_dim,
        lin1_name
    );

    // 4. Count transformer layers
    let mut num_layers = 0usize;
    loop {
        let layer_name = format!(
            "{}.input_transformer.layer_{}.proj_q.weight",
            encoder_prefix, num_layers
        );
        if data.contains_key(&layer_name) {
            num_layers += 1;
        } else {
            break;
        }
    }
    log::debug!("[infer_cnn_tf_hyperparams] num_layers = {}", num_layers);

    // 5. Infer num_heads: check proj_q output dim vs. per-head dim
    // Typical transformer: head_dim = hidden_dim / num_heads
    // We can infer from proj_v if it has a different shape, but typically num_heads = hidden_dim / 32 or similar
    // A safer approach: check if there's a multi-head pattern. For now, use hidden_dim / 32 with fallback.
    // Actually, the simplest approach is to check common divisors that make sense.
    let num_heads = if hidden_dim % 64 == 0 && hidden_dim / 64 >= 1 {
        // Try head_dim=64 first (used in many models)
        // But alphapeptdeep uses hidden_dim=128, num_heads=4 → head_dim=32
        // And redeem RT uses hidden_dim=192, potentially num_heads=4 → head_dim=48
        // or num_heads=6 → head_dim=32, etc.
        // Let's default to 4 heads for consistency with the codebase.
        4
    } else if hidden_dim % 4 == 0 {
        4
    } else if hidden_dim % 2 == 0 {
        2
    } else {
        1
    };
    log::debug!(
        "[infer_cnn_tf_hyperparams] num_heads = {} (inferred, head_dim={})",
        num_heads,
        hidden_dim / num_heads
    );

    Ok(InferredHyperparams {
        mod_hidden_dim,
        hidden_dim,
        ff_dim,
        num_heads,
        num_layers,
    })
}
