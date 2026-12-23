//! Reusable training primitives for Candle models.
use crate::{
    optim::{AdamW, AdamWConfig},
    schedule::{CosineWithWarmup, LRScheduler},
};
use anyhow::{Context, Result};
use candle_core::Tensor;
use candle_nn::VarMap;
use std::path::{Path, PathBuf};

/// A model whose loss can be evaluated for one batch.
///
/// The `train` flag is passed to the model's forward path so architectures can
/// enable training-only behavior such as dropout without requiring mutable mode
/// switches.
pub trait Trainable {
    type Batch;
    fn loss(&self, batch: &Self::Batch, train: bool) -> candle_core::Result<Tensor>;
    fn varmap(&self) -> &VarMap;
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
}

/// Per-epoch losses returned by [`train`].
#[derive(Debug, Clone, PartialEq)]
pub struct EpochReport {
    pub epoch: usize,
    pub train_loss: f64,
    pub val_loss: Option<f64>,
}

/// Summary of a completed or early-stopped training run.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TrainReport {
    pub epochs: Vec<EpochReport>,
    pub best_epoch: Option<usize>,
    pub best_val_loss: Option<f64>,
}

/// Train a model with AdamW, cosine warmup, validation early stopping and
/// optional epoch checkpoints.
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
    let warmup_steps = config
        .warmup_fraction
        .map(|fraction| ((total_steps as f64) * fraction).round() as usize)
        .unwrap_or(0);
    let mut optimizer = AdamW::new(
        model.varmap(),
        AdamWConfig {
            learning_rate: config.learning_rate,
            ..Default::default()
        },
    )?;
    let mut scheduler = CosineWithWarmup::new(config.learning_rate, warmup_steps, total_steps, 0.5);
    let mut report = TrainReport::default();
    let mut best = f64::INFINITY;
    let mut stale = 0usize;

    for epoch in 0..config.epochs {
        let batches = if epoch == 0 {
            first_batches
                .take()
                .expect("first epoch batches unavailable")
        } else {
            train_batches(epoch)
        };
        let mut train_sum = 0.0;
        for batch in &batches {
            let loss = model.loss(batch, true)?;
            train_sum += loss.to_scalar::<f32>()? as f64;
            optimizer.backward_step(&loss, None)?;
            scheduler.step();
            optimizer.set_learning_rate(scheduler.get_last_lr())?;
        }
        let train_loss = train_sum / batches.len().max(1) as f64;
        let val_loss = val_batches
            .as_mut()
            .map(|make_batches| -> Result<f64> {
                let batches = make_batches(epoch);
                let mut sum = 0.0;
                for batch in &batches {
                    sum += model.loss(batch, false)?.to_scalar::<f32>()? as f64;
                }
                Ok(sum / batches.len().max(1) as f64)
            })
            .transpose()?;

        if let Some(value) = val_loss {
            if value < best {
                best = value;
                stale = 0;
                report.best_epoch = Some(epoch);
                report.best_val_loss = Some(value);
                save_checkpoint(model.varmap(), config, epoch, "val")?;
            } else {
                stale += 1;
                if stale >= config.early_stopping_patience {
                    report.epochs.push(EpochReport {
                        epoch,
                        train_loss,
                        val_loss,
                    });
                    break;
                }
            }
        } else {
            save_checkpoint(model.varmap(), config, epoch, "train")?;
        }
        report.epochs.push(EpochReport {
            epoch,
            train_loss,
            val_loss,
        });
    }
    Ok(report)
}

fn save_checkpoint(varmap: &VarMap, config: &TrainConfig, epoch: usize, kind: &str) -> Result<()> {
    let Some(dir) = &config.checkpoint_dir else {
        return Ok(());
    };
    std::fs::create_dir_all(dir)
        .with_context(|| format!("creating checkpoint directory {}", dir.display()))?;
    let context = match kind {
        "train" => "",
        "val" => "_best_val",
        other => anyhow::bail!("invalid checkpoint context: {other}"),
    };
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

/// Load a VarMap checkpoint from disk.
pub fn load_checkpoint(varmap: &mut VarMap, path: impl AsRef<Path>) -> Result<()> {
    varmap
        .load(path.as_ref())
        .with_context(|| format!("loading checkpoint {}", path.as_ref().display()))?;
    Ok(())
}
