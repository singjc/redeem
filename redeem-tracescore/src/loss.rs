//! Training loss: BCE on every labelled window plus a listwise term per pair group.
//!
//! The listwise term is the cross-entropy of picking the consensus window among all windows of its
//! target-decoy pair group in the batch (the target's other candidate peaks and the decoy's
//! windows). It ranks the right peak above wrong peaks and above the own decoy at once.

use candle_core::{Result, Tensor, D};

/// Numerically stable mean BCE with logits.
pub fn bce_with_logits(logit: &Tensor, label: &Tensor) -> Result<Tensor> {
    // max(l, 0) - l y + log(1 + exp(-|l|))
    let softplus = (logit.abs()?.neg()?.exp()? + 1.0)?.log()?;
    ((logit.relu()? - (logit * label)?)? + softplus)?.mean_all()
}

/// Mean over groups with a positive of `logsumexp(group logits) - positive logit`.
///
/// `group` holds dense group indices `[B]` (u32), `groups` their count.
pub fn listwise(logit: &Tensor, label: &Tensor, group: &Tensor, groups: usize) -> Result<Tensor> {
    let device = logit.device();
    // A shared shift keeps exp() finite. Gradients do not depend on it.
    let shift = logit.max_keepdim(D::Minus1)?.detach();
    let e = logit.broadcast_sub(&shift)?.exp()?;
    let sum = Tensor::zeros(groups, logit.dtype(), device)?.index_add(group, &e, 0)?;
    let lse = (sum + 1e-30)?.log()?.broadcast_add(&shift)?;
    let pos_logit =
        Tensor::zeros(groups, logit.dtype(), device)?.index_add(group, &(logit * label)?, 0)?;
    let has_pos = Tensor::zeros(groups, logit.dtype(), device)?
        .index_add(group, label, 0)?
        .clamp(0.0, 1.0)?;
    let count = (has_pos.sum_all()? + 1e-6)?;
    ((lse - pos_logit)? * &has_pos)?
        .sum_all()?
        .broadcast_div(&count)
}
