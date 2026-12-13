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

/// Mean over groups with a positive of `logsumexp(group logits) - logsumexp(positive logits)`,
/// i.e. `-log` of the softmax mass on the consensus windows. A group can have several positive
/// windows (neighbouring candidates within the apex tolerance), so the positives share the mass
/// and the term is never negative.
///
/// `group` holds dense group indices `[B]` (u32), `groups` their count.
pub fn listwise(logit: &Tensor, label: &Tensor, group: &Tensor, groups: usize) -> Result<Tensor> {
    let device = logit.device();
    // A shared shift keeps exp() finite. Gradients do not depend on it.
    let shift = logit.max_keepdim(D::Minus1)?.detach();
    let e = logit.broadcast_sub(&shift)?.exp()?;
    let zeros = || Tensor::zeros(groups, logit.dtype(), device);
    let all = zeros()?.index_add(group, &e, 0)?;
    let pos = zeros()?.index_add(group, &(&e * label)?, 0)?;
    let has_pos = zeros()?.index_add(group, label, 0)?.clamp(0.0, 1.0)?;
    let count = (has_pos.sum_all()? + 1e-6)?;
    let per_group = ((all + 1e-30)?.log()? - (pos + 1e-30)?.log()?)?;
    (per_group * &has_pos)?.sum_all()?.broadcast_div(&count)
}

/// Bag (precursor) logits: the max over each bag's windows. `index` is `[bags, K]` (u32) row
/// indices into `logit`, padded with `logit.len()` (a -1e4 sentinel).
pub fn bag_max(logit: &Tensor, index: &Tensor) -> Result<Tensor> {
    let pad = Tensor::full(-1e4f32, 1, logit.device())?.to_dtype(logit.dtype())?;
    let ext = Tensor::cat(&[logit, &pad], 0)?;
    let (bags, k) = index.dims2()?;
    ext.index_select(&index.flatten_all()?, 0)?.reshape((bags, k))?.max(1)
}

/// Mean `softplus(-(target - decoy))` over (target bag, decoy bag) index pairs.
pub fn pairwise(bag_logit: &Tensor, target: &Tensor, decoy: &Tensor) -> Result<Tensor> {
    let x = (bag_logit.index_select(target, 0)? - bag_logit.index_select(decoy, 0)?)?;
    // softplus(-x) = max(-x, 0) + log(1 + exp(-|x|))
    (x.neg()?.relu()? + (x.abs()?.neg()?.exp()? + 1.0)?.log()?)?.mean_all()
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn listwise_multi_positive() {
        let d = Device::Cpu;
        // Group 0: two positives with equal logits and one negative. Group 1: no positive.
        let logit = Tensor::new(&[2.0f32, 2.0, 0.0, 5.0], &d).unwrap();
        let label = Tensor::new(&[1.0f32, 1.0, 0.0, 0.0], &d).unwrap();
        let group = Tensor::new(&[0u32, 0, 0, 1], &d).unwrap();
        let v = listwise(&logit, &label, &group, 2)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let expect = ((2.0f32.exp() * 2.0 + 1.0) / (2.0f32.exp() * 2.0)).ln();
        assert!((v - expect).abs() < 1e-5, "{v} vs {expect}");
        assert!(v >= 0.0);
    }
}
