//! TraceScore v6: a library-free signal tower and a small library head (round 6).
//!
//! The signal tower sees only the scan-aligned traces of a window (12 fragments, 3 MS1 isotopes), their ppm errors,
//! mobility profiles and the token x token co-elution matrix: no m/z, no library intensities, no RT, no run-level
//! values. It is trained across datasets and then frozen. The library head combines the tower's token embeddings with
//! the library intensity shares and the library RT error; a fusion head gives the final logit and a small embedding
//! for the per-run GBM.

pub mod data;
pub mod model;
pub mod train;

pub use crate::v5::{IMB, ISO, K, T, TOK};

/// Trace channels per token and slot: log intensity relative to the window maximum (scaled to [0, 1]), linear share
/// of the window maximum, log intensity above the window noise level / 5, ppm error / tolerance, slot valid, masked.
pub const CH: usize = 6;
/// Token flags: is fragment, isotope one-hot (3), present.
pub const TM: usize = 5;
/// Mobility features per token: profile shape (8) and log total / 10.
pub const TIM: usize = IMB + 1;
/// Per-token scalars: share of slots with signal, token maximum above the window noise level / 5.
pub const TSC: usize = 2;
/// Library features per fragment: intensity share, rank / 12, present.
pub const LIBF: usize = 3;
/// Window RT features of the library head: RT error / tolerance (clipped), finite flag.
pub const RTF: usize = 2;
/// Window shape features of the library head: apex coverage of present fragments, top fragment share of the apex
/// signal, mean co-elution among apex fragments, cosine of apex intensities vs library intensities.
pub const WF: usize = 4;
/// Embedding width given to the per-run GBM.
pub const EMB: usize = 16;
/// Prediction columns per row: signal, library, fused logits and the embedding.
pub const PRED: usize = 3 + EMB;
