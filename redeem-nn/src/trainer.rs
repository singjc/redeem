//! Reusable training primitives for Candle models.
use crate::{
    progress::Progress,
    schedule::{CosineWithWarmup, LRScheduler},
};
use anyhow::{Context, Result};
use candle_core::Tensor;
use candle_core::Var;
use candle_nn::{Optimizer, ParamsAdamW, VarMap};
use std::path::PathBuf;

/// Optional per-batch quality metrics computed alongside the loss.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BatchMetrics {
    pub accuracy: Option<f32>,
    pub mae: Option<f32>,
    pub rmse: Option<f32>,
    pub r2: Option<f32>,
}

/// A model whose loss can be evaluated for one batch.
///
/// The `train` flag is passed to the model's forward path so architectures can
/// enable training-only behavior such as dropout without requiring mutable mode
/// switches.
pub trait Trainable {
    type Batch;
    fn loss(&self, batch: &Self::Batch, train: bool) -> candle_core::Result<Tensor>;
    fn varmap(&self) -> &VarMap;
    /// Loss plus metrics from one forward pass. Defaults to no metrics.
    fn loss_with_metrics(
        &self,
        batch: &Self::Batch,
        train: bool,
    ) -> candle_core::Result<(Tensor, BatchMetrics)> {
        Ok((self.loss(batch, train)?, BatchMetrics::default()))
    }
}

/// Configuration shared by the generic supervised trainer.
#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub learning_rate: f64,
    pub epochs: usize,
    pub early_stopping_patience: usize,
    pub warmup_fraction: Option<f64>,
    pub checkpoint_dir: Option<PathBuf>,
    pub checkpoint_prefix: String,
    pub trainable_prefixes: Option<Vec<String>>,
}

/// Per-epoch losses returned by [`train`].
#[derive(Debug, Clone, PartialEq)]
pub struct EpochReport {
    pub epoch: usize,
    pub train_loss: f64,
    pub val_loss: Option<f64>,
}

/// One optimizer (or validation) step, as recorded by the legacy trainer.
#[derive(Debug, Clone, PartialEq)]
pub struct StepReport {
    pub epoch: usize,
    pub step: usize,
    pub learning_rate: f64,
    pub loss: f32,
    pub validation: bool,
    pub metrics: BatchMetrics,
}

/// Summary of a completed or early-stopped training run.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TrainReport {
    pub epochs: Vec<EpochReport>,
    pub steps: Vec<StepReport>,
    pub best_epoch: Option<usize>,
    pub best_val_loss: Option<f64>,
}

fn mean_std(values: &[f32]) -> (f32, f32) {
    let avg = values.iter().sum::<f32>() / values.len() as f32;
    let var = values.iter().map(|v| (v - avg).powi(2)).sum::<f32>() / values.len() as f32;
    (avg, var.sqrt())
}

/// Train a model with AdamW, cosine warmup, validation early stopping and
/// optional epoch checkpoints. Step order, checkpointing and logging follow
/// the legacy peptdeep `ModelInterface::train`.
pub fn train<M, F, V>(
    model: &M,
    config: &TrainConfig,
    mut train_batches: F,
    mut val_batches: Option<V>,
) -> Result<TrainReport>
where
    M: Trainable,
    F: FnMut(usize) -> Vec<M::Batch>,
    V: FnMut(usize) -> Vec<M::Batch>,
{
    let mut first_batches = Some(train_batches(0));
    let steps_per_epoch = first_batches.as_ref().map_or(1, Vec::len).max(1);
    let total_steps = steps_per_epoch.saturating_mul(config.epochs).max(1);
    let warmup_steps = (config.warmup_fraction.unwrap_or(0.12).clamp(0.0, 1.0)
        * total_steps as f64)
        .ceil() as usize;
    // Same selection as the legacy peptdeep trainer: never train metadata
    // tensors, an empty prefix list trains everything, and prefixes that match
    // nothing fall back to all variables.
    let prefixes = config.trainable_prefixes.as_deref().unwrap_or_default();
    let vars = {
        let data = model.varmap().data().lock().unwrap();
        let pick = |all: bool| -> Vec<Var> {
            data.iter()
                .filter(|(n, _)| !is_metadata(n))
                .filter(|(n, _)| all || prefixes.iter().any(|p| n.starts_with(p.as_str())))
                .map(|(_, v)| v.clone())
                .collect()
        };
        let selected = pick(prefixes.is_empty());
        if selected.is_empty() {
            pick(true)
        } else {
            selected
        }
    };
    anyhow::ensure!(!vars.is_empty(), "No trainable model variables found");
    let params = ParamsAdamW {
        lr: config.learning_rate,
        ..Default::default()
    };
    let mut optimizer = candle_nn::AdamW::new(vars, params)?;
    let mut scheduler = CosineWithWarmup::new(config.learning_rate, warmup_steps, total_steps, 0.5);
    let mut report = TrainReport::default();
    let mut best = f32::INFINITY;
    let mut stale = 0usize;
    let mut step = 0usize;
    let mut val_step = 0usize;

    for epoch in 0..config.epochs {
        let batches = match first_batches.take() {
            Some(batches) => batches,
            None => train_batches(epoch),
        };
        let progress = Progress::new(batches.len(), &format!("[training] Epoch {}: ", epoch));
        let mut losses = Vec::with_capacity(batches.len());
        for batch in &batches {
            let (loss, metrics) = model.loss_with_metrics(batch, true)?;
            optimizer.backward_step(&loss)?;
            optimizer.set_learning_rate(scheduler.get_last_lr());
            scheduler.step();
            let loss = loss.to_vec0::<f32>().unwrap_or(999.0);
            losses.push(loss);
            report.steps.push(StepReport {
                epoch,
                step,
                learning_rate: scheduler.get_last_lr(),
                loss,
                validation: false,
                metrics,
            });
            step += 1;
            progress.update_description(&format!("[training] Epoch {}: Loss: {:.4}", epoch, loss));
            progress.inc();
            if loss.is_nan() {
                log::error!("Loss is NaN, stopping training.");
                anyhow::bail!("Loss is NaN, stopping training.");
            }
        }
        let (train_loss, train_std) = mean_std(&losses);

        let Some(make_val) = val_batches.as_mut() else {
            report.epochs.push(EpochReport {
                epoch,
                train_loss: train_loss as f64,
                val_loss: None,
            });
            progress.update_description(&format!(
                "Epoch {}: Avg. Train Loss: {:.4} (±{:.4})",
                epoch, train_loss, train_std
            ));
            progress.finish();
            save_checkpoint(model.varmap(), config, epoch, false)?;
            continue;
        };
        let val = make_val(epoch);
        let mut val_losses = Vec::with_capacity(val.len());
        for (idx, batch) in val.iter().enumerate() {
            let (loss, metrics) = model.loss_with_metrics(batch, false)?;
            let loss = loss.to_vec0::<f32>()?;
            val_losses.push(loss);
            report.steps.push(StepReport {
                epoch,
                step: val_step + idx,
                learning_rate: scheduler.get_last_lr(),
                loss,
                validation: true,
                metrics,
            });
        }
        val_step += val.len();
        let (val_loss, val_std) = mean_std(&val_losses);
        report.epochs.push(EpochReport {
            epoch,
            train_loss: train_loss as f64,
            val_loss: Some(val_loss as f64),
        });
        progress.update_description(&format!(
            "Epoch {}: Avg. Train Loss: {:.4} (±{:.4}) | Avg. Val. Loss: {:.4} (±{:.4})",
            epoch, train_loss, train_std, val_loss, val_std
        ));
        progress.finish();

        if val_loss < best {
            best = val_loss;
            stale = 0;
            report.best_epoch = Some(epoch);
            report.best_val_loss = Some(val_loss as f64);
            save_checkpoint(model.varmap(), config, epoch, true)?;
        } else {
            stale += 1;
            if stale >= config.early_stopping_patience {
                log::info!(
                    "Early stopping triggered after {} epochs without validation loss improvement.",
                    config.early_stopping_patience
                );
                break;
            }
            save_checkpoint(model.varmap(), config, epoch, false)?;
        }
    }
    Ok(report)
}

fn is_metadata(name: &str) -> bool {
    name.starts_with("__redeem_metadata.")
}

fn save_checkpoint(
    varmap: &VarMap,
    config: &TrainConfig,
    epoch: usize,
    best_val: bool,
) -> Result<()> {
    let Some(dir) = &config.checkpoint_dir else {
        return Ok(());
    };
    std::fs::create_dir_all(dir)
        .with_context(|| format!("creating checkpoint directory {}", dir.display()))?;
    let context = if best_val { "_best_val" } else { "" };
    if epoch > 0 {
        let previous = dir.join(format!(
            "{}{}_ckpt_model_epoch_{}.safetensors",
            config.checkpoint_prefix,
            context,
            epoch - 1
        ));
        if previous.exists() {
            std::fs::remove_file(&previous)?;
        }
    }
    let path = dir.join(format!(
        "{}{}_ckpt_model_epoch_{}.safetensors",
        config.checkpoint_prefix, context, epoch
    ));
    varmap
        .save(&path)
        .with_context(|| format!("saving checkpoint {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use candle_nn::Init;

    struct Toy(VarMap);
    impl Trainable for Toy {
        type Batch = ();
        fn loss(&self, _: &(), _: bool) -> candle_core::Result<Tensor> {
            let data = self.0.data().lock().unwrap();
            data["head.w"].as_tensor().sum_all()? + data["body.w"].as_tensor().sum_all()?
        }
        fn varmap(&self) -> &VarMap {
            &self.0
        }
    }

    fn run(prefixes: Option<Vec<String>>) -> (f32, f32) {
        let varmap = VarMap::new();
        for name in ["head.w", "body.w"] {
            varmap
                .get((2,), name, Init::Const(1.0), DType::F32, &Device::Cpu)
                .unwrap();
        }
        let model = Toy(varmap);
        let config = TrainConfig {
            learning_rate: 0.1,
            epochs: 1,
            early_stopping_patience: 1,
            warmup_fraction: Some(0.0),
            checkpoint_dir: None,
            checkpoint_prefix: String::new(),
            trainable_prefixes: prefixes,
        };
        train(&model, &config, |_| vec![()], None::<fn(usize) -> Vec<()>>).unwrap();
        let data = model.0.data().lock().unwrap();
        let first = |n: &str| data[n].as_tensor().to_vec1::<f32>().unwrap()[0];
        (first("head.w"), first("body.w"))
    }

    #[test]
    fn trainable_prefixes_freeze_other_variables() {
        let (head, body) = run(Some(vec!["head.".into()]));
        assert!(head < 1.0);
        assert_eq!(body, 1.0);
    }

    #[test]
    fn empty_or_unmatched_prefixes_train_everything() {
        for prefixes in [None, Some(vec![]), Some(vec!["missing.".into()])] {
            let (head, body) = run(prefixes);
            assert!(head < 1.0 && body < 1.0);
        }
    }
}
