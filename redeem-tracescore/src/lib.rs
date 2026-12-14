//! TraceScore: a pretrained scorer of candidate DIA peak groups from their extracted fragment and
//! MS1 traces.
//!
//! OpenDIA extracts, for every candidate window, a fragment tensor (12 slots x 32 RT bins x 8 ion
//! mobility bins), MS1 traces, per-fragment metadata, window scalars and run descriptors. This
//! crate reads the dumps of those inputs, trains the model on consensus labels, predicts, and
//! exports an ONNX graph with the input and output names that OpenDIA loads (see README.md).

pub mod building_blocks;
pub mod checkpoint;
pub mod config;
pub mod data;
#[cfg(feature = "onnx-export")]
pub mod export;
pub mod loss;
pub mod model;
pub mod train;
pub mod v5;
pub mod v6;

/// Fragment slots per window.
pub const FRAGMENTS: usize = 12;
/// Retention time bins per trace.
pub const RT_BINS: usize = 32;
/// Ion mobility bins per trace.
pub const IM_BINS: usize = 8;
/// MS1 channels (monoisotope trace, first isotope, reserved).
pub const MS1_CHANNELS: usize = 3;
/// Metadata values per fragment slot (library intensity, charge, ion type, m/z ratio, ppm error).
pub const FMETA: usize = 5;
/// Values of one fragment tensor.
pub const FRAG_SIZE: usize = FRAGMENTS * RT_BINS * IM_BINS;
/// Values of one MS1 block.
pub const MS1_SIZE: usize = MS1_CHANNELS * RT_BINS;
/// Values of one metadata block.
pub const FMETA_SIZE: usize = FRAGMENTS * FMETA;
/// Run descriptor names in OpenDIA order (`traceModelRunDescriptorNames`).
pub const RUN_DESCRIPTORS: [&str; 12] = [
    "has_im",
    "cycle_time_s",
    "rt_tolerance_s",
    "im_tolerance",
    "ms1_tol_ppm",
    "ms2_tol_ppm",
    "median_peak_width_s",
    "gradient_s",
    "rt_bin_s",
    "instrument_tof_timstof",
    "instrument_astral",
    "instrument_orbitrap",
];
