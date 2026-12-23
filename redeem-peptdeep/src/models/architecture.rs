use candle_core::{Result, Tensor};
use candle_nn::VarMap;

/// Minimal forward/checkpoint contract for a peptdeep architecture.
pub trait Architecture {
    fn forward_t(&self, input: &Tensor, train: bool) -> Result<Tensor>;
    fn varmap(&self) -> &VarMap;
    fn architecture_name(&self) -> &'static str;
    /// MS2 intensities below this (after apex scaling) are zeroed.
    fn min_pred_intensity(&self) -> f32 {
        0.0
    }
}
