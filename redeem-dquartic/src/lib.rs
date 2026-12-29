//! ReDeeM dquartic.
//!
//! - DIA MS/MS deconvolution: precursor-centred trace extraction ([`extract`], [`window`]),
//!   the single-query and joint candidate models ([`model`], [`joint`]), interference
//!   augmentation ([`joint_mix`]), training ([`train`], [`train_joint`]) and tiled inference
//!   to pseudo-spectra ([`deconvolve`], [`deconvolve_joint`], [`export`]). The `dquartic`
//!   binary drives these.
//! - Spectrum-conditioned de novo peptide generation ([`denovo`]).

pub mod batch;
pub mod deconvolve;
pub mod deconvolve_joint;
pub mod denovo;
pub mod export;
pub mod extract;
pub mod joint;
pub mod joint_mix;
pub mod joint_wide;
pub mod library;
pub mod model;
pub mod source_prior;
pub mod telemetry;
pub mod train;
pub mod train_joint;
pub mod window;
