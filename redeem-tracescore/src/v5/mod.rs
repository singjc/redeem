//! TraceScore v5: scan-aligned traces (dump v3) with candidate, sibling and interference context.
//!
//! Per window the dump holds 32 scan-aligned slots of 12 fragment traces and 3 MS1 isotope traces (intensity and ppm
//! error), mobility profiles, slot RT offsets, and (from `r5_prep.py`) labels, 12 context neighbours with edge
//! features, window scalars and fragment metadata. The encoder turns one window into an embedding; the context block
//! lets each window attend to its neighbours' embeddings; heads give the score and a small embedding for the per-run
//! GBM. Self-supervised pretraining (masked trace reconstruction, fragment swap detection, library intensity
//! prediction) uses no labels.

pub mod data;
pub mod model;
pub mod train;

/// Fragment tokens per window.
pub const K: usize = 12;
/// MS1 isotope tokens per window.
pub const ISO: usize = 3;
/// Trace tokens (fragments then isotopes).
pub const TOK: usize = K + ISO;
/// Scan-aligned slots per trace (apex at T / 2).
pub const T: usize = 32;
/// Mobility bins of the profiles.
pub const IMB: usize = 8;
/// Input channels per token and slot: linear intensity / window max, log intensity relative to the window max
/// (scaled to [0, 1]), ppm error / tolerance, slot valid, slot RT offset / 10 s, masked flag.
pub const CH: usize = 6;
/// Token metadata: library intensity, fragment m/z / 2000, in search library, present, is fragment, isotope one-hot.
pub const TMETA: usize = 8;
/// Mobility features per token: the profile shape (8) and log total / 10.
pub const TIM: usize = IMB + 1;
/// Window scalars given to the model (WMETA columns 0..10 and three derived values).
pub const SCAL: usize = 13;
/// Context neighbours per window.
pub const KN: usize = 12;
/// Edge features per neighbour.
pub const EDGE: usize = 16;
/// Columns of `<stem>.wmeta.f32`.
pub const WMETA: usize = 48;
/// Embedding width given to the per-run GBM.
pub const EMB: usize = 16;
