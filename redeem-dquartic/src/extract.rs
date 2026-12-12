//! Run-level trace store for DIA deconvolution, plus precursor-centred window assembly.
//!
//! A raw DIA run is written once, independent of how many precursors are queried later:
//!
//! 1. [`Run::read`] loads MS1 scans and groups MS2 scans by isolation window.
//! 2. [`Run::snap_tracks`] groups each window's centroids (all scans of the run) into m/z tracks
//!    no wider than `ppm`, moves every peak to its track's intensity-weighted m/z and drops
//!    peaks that are not part of a run of `min_points` consecutive scans (isolated noise).
//! 3. [`Run::write`] stores one zstd Parquet row per scan (format version [`FORMAT`]):
//!
//! | column | type | meaning |
//! |---|---|---|
//! | `level` | u8 | 1 = MS1, 2 = MS2 |
//! | `window` | u16 | MS2 window index (0 for MS1) |
//! | `lo`, `hi` | f32 | isolation range (0 for MS1) |
//! | `rt` | f32 | seconds |
//! | `mz` | list<f32> | track m/z, ascending; equal values across scans = same track |
//! | `int` | list<u16> | `q = round(log2(1 + I) * 1024)`, decode `2^(q / 1024) - 1` (< 0.07 % error) |
//!
//! [`Run::load`] reads the store back and [`extract`] assembles, for one query precursor, the
//! dense `[track, scan]` MS1 and MS2 matrices that the model consumes, on the fly.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use andes_input::{MzMLReader, SciexReader, Spectrum, ThermoRawReader, TimsTofReader};
use anyhow::{bail, Context, Result};
use arrow::array::{AsArray, ArrayRef, Float32Array, ListArray, PrimitiveArray, UInt16Array, UInt8Array};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{
    ArrowPrimitiveType, DataType, Field, FieldRef, Float32Type, Schema, UInt16Type, UInt8Type,
};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use rayon::prelude::*;
use serde::Deserialize;

pub const FORMAT: &str = "2";
/// Extra m/z kept on each side of the co-isolated range for MS1 (covers M-1 isotopes at z = 1).
pub const MS1_MARGIN_TH: f64 = 1.1;
/// Scans per Parquet row group.
const ROW_GROUP: usize = 4096;

pub struct Scan {
    pub rt: f64,
    /// Sorted by m/z.
    pub peaks: Vec<(f64, f32)>,
}

impl Scan {
    pub fn new(rt: f64, mut peaks: Vec<(f64, f32)>) -> Self {
        peaks.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        Self { rt, peaks }
    }
}

pub struct Window {
    pub lo: f64,
    pub hi: f64,
    /// Sorted by RT.
    pub scans: Vec<Scan>,
}

pub struct Run {
    /// Sorted by RT.
    pub ms1: Vec<Scan>,
    /// Sorted by `lo`.
    pub windows: Vec<Window>,
}

impl Run {
    /// Reads a whole DIA run: mzML(.gz), Thermo `.raw`, Bruker `.d` or SCIEX `.wiff`.
    // ponytail: holds the full run in RAM (a few GB for Astral); stream by RT block if that bites.
    pub fn read(path: &Path) -> Result<Self> {
        const CHUNK: usize = 4096;
        let mut ms2: Vec<Spectrum> = Vec::new();
        let on_chunk = |c: Vec<Spectrum>, _: andes_input::Ms1Link| ms2.extend(c);
        let name = path.to_string_lossy().to_ascii_lowercase();
        let name = name.trim_end_matches('/');
        let ((n_err, errs), ms1) = if name.ends_with(".d") {
            let mut r = TimsTofReader::open(path)?.with_run_ms1_capture(true);
            (r.read_with_ms1_chunked(CHUNK, usize::MAX, on_chunk), r.take_run_ms1())
        } else if name.ends_with(".wiff") {
            let mut r = SciexReader::open(path)?.with_run_ms1_capture(true);
            (r.read_with_ms1_chunked(CHUNK, usize::MAX, on_chunk), r.take_run_ms1())
        } else if name.ends_with(".raw") {
            let mut r = ThermoRawReader::open(path)?
                .with_parallel_reads(rayon::current_num_threads())
                .with_run_ms1_capture(true);
            (r.read_with_ms1_chunked(CHUNK, usize::MAX, on_chunk), r.take_run_ms1())
        } else {
            let buf = andes_input::open_buf_maybe_gz(path).context("open mzML")?;
            let mut r = MzMLReader::new(buf).with_run_ms1_capture(true);
            (r.read_with_ms1_chunked(CHUNK, usize::MAX, on_chunk), r.take_run_ms1())
        };
        if n_err > 0 {
            eprintln!("warning: {n_err} unreadable spectra, first: {:?}", errs.first());
        }

        let ms1 = ms1.into_iter().map(|s| Scan::new(s.rt, s.peaks)).collect();
        // One window per distinct isolation range (and diaPASEF scan range).
        let mut windows: HashMap<(i64, i64, Option<(u32, u32)>), Window> = HashMap::new();
        for s in ms2 {
            let (Some(rt), Some(lo), Some(hi)) =
                (s.rt_seconds, s.isolation_lower_offset, s.isolation_upper_offset)
            else {
                continue;
            };
            let target = s.isolation_target_mz.unwrap_or(s.precursor_mz);
            let (lo, hi) = (target - lo, target + hi);
            let key = ((lo * 1e4).round() as i64, (hi * 1e4).round() as i64, s.mobility_window);
            windows
                .entry(key)
                .or_insert_with(|| Window { lo, hi, scans: Vec::new() })
                .scans
                .push(Scan::new(rt, s.peaks));
        }
        Ok(Self::sorted(ms1, windows.into_values().collect()))
    }

    fn sorted(mut ms1: Vec<Scan>, mut windows: Vec<Window>) -> Self {
        ms1.sort_by(|a, b| a.rt.total_cmp(&b.rt));
        windows.retain(|w| !w.scans.is_empty());
        for w in &mut windows {
            w.scans.sort_by(|a, b| a.rt.total_cmp(&b.rt));
        }
        windows.sort_by(|a, b| a.lo.total_cmp(&b.lo));
        Self { ms1, windows }
    }

    /// Number of peaks and their summed intensity.
    pub fn n_peaks(&self) -> (usize, f64) {
        let all = self.ms1.iter().chain(self.windows.iter().flat_map(|w| &w.scans));
        all.fold((0, 0.0), |(n, i), s| {
            (n + s.peaks.len(), i + s.peaks.iter().map(|p| p.1 as f64).sum::<f64>())
        })
    }

    /// Snaps MS1 and every MS2 window to run-level m/z tracks (see module docs).
    pub fn snap_tracks(&mut self, ppm: f64, min_points: usize) {
        snap(&mut self.ms1, ppm, min_points);
        self.windows.par_iter_mut().for_each(|w| snap(&mut w.scans, ppm, min_points));
    }

    /// Writes the run store.
    pub fn write(&self, path: &Path, metadata: HashMap<String, String>) -> Result<()> {
        let mut metadata = metadata;
        metadata.insert("dquartic_format".into(), FORMAT.into());
        metadata.insert("dquartic_intensity".into(), "u16 q, I = 2^(q/1024) - 1".into());
        let schema = Arc::new(Schema::new_with_metadata(
            vec![
                Field::new("level", DataType::UInt8, false),
                Field::new("window", DataType::UInt16, false),
                Field::new("lo", DataType::Float32, false),
                Field::new("hi", DataType::Float32, false),
                Field::new("rt", DataType::Float32, false),
                Field::new("mz", DataType::List(item::<Float32Type>()), false),
                Field::new("int", DataType::List(item::<UInt16Type>()), false),
            ],
            metadata,
        ));
        let props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?))
            .set_max_row_group_row_count(Some(ROW_GROUP))
            .build();
        let file = File::create(path).with_context(|| format!("create {}", path.display()))?;
        let mut w = ArrowWriter::try_new(file, schema.clone(), Some(props))?;

        // (level, window, lo, hi, scans)
        let mut groups = vec![(1u8, 0u16, 0.0, 0.0, &self.ms1)];
        for (i, win) in self.windows.iter().enumerate() {
            groups.push((2, u16::try_from(i)?, win.lo, win.hi, &win.scans));
        }
        for (level, window, lo, hi, scans) in groups {
            for chunk in scans.chunks(ROW_GROUP) {
                let n = chunk.len();
                let mz: Vec<Vec<f32>> =
                    chunk.iter().map(|s| s.peaks.iter().map(|p| p.0 as f32).collect()).collect();
                let int: Vec<Vec<u16>> =
                    chunk.iter().map(|s| s.peaks.iter().map(|p| quantize(p.1)).collect()).collect();
                let cols: Vec<ArrayRef> = vec![
                    Arc::new(UInt8Array::from(vec![level; n])),
                    Arc::new(UInt16Array::from(vec![window; n])),
                    Arc::new(Float32Array::from(vec![lo as f32; n])),
                    Arc::new(Float32Array::from(vec![hi as f32; n])),
                    Arc::new(Float32Array::from_iter_values(chunk.iter().map(|s| s.rt as f32))),
                    list::<Float32Type>(&mz),
                    list::<UInt16Type>(&int),
                ];
                w.write(&RecordBatch::try_new(schema.clone(), cols)?)?;
            }
        }
        w.close()?;
        Ok(())
    }

    /// Reads a run store written by [`Run::write`].
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut ms1 = Vec::new();
        let mut windows: Vec<Window> = Vec::new();
        for batch in ParquetRecordBatchReaderBuilder::try_new(file)?.build()? {
            let b = batch?;
            let level = b.column(0).as_primitive::<UInt8Type>();
            let window = b.column(1).as_primitive::<UInt16Type>();
            let lo = b.column(2).as_primitive::<Float32Type>();
            let hi = b.column(3).as_primitive::<Float32Type>();
            let rt = b.column(4).as_primitive::<Float32Type>();
            let mz = b.column(5).as_list::<i32>();
            let int = b.column(6).as_list::<i32>();
            for r in 0..b.num_rows() {
                let m = mz.value(r);
                let q = int.value(r);
                let peaks = m
                    .as_primitive::<Float32Type>()
                    .values()
                    .iter()
                    .zip(q.as_primitive::<UInt16Type>().values())
                    .map(|(&m, &q)| (m as f64, dequantize(q)))
                    .collect();
                let scan = Scan { rt: rt.value(r) as f64, peaks };
                if level.value(r) == 1 {
                    ms1.push(scan);
                    continue;
                }
                let i = window.value(r) as usize;
                if i == windows.len() {
                    windows.push(Window { lo: lo.value(r) as f64, hi: hi.value(r) as f64, scans: Vec::new() });
                } else if i > windows.len() {
                    bail!("window {i} out of order in {}", path.display());
                }
                windows[i].scans.push(scan);
            }
        }
        Ok(Self::sorted(ms1, windows))
    }
}

/// Snaps the peaks of `scans` to m/z tracks no wider than `ppm`, keeping only peaks inside runs
/// of at least `min_points` consecutive scans.
// ponytail: greedy tracks anchored at their lowest m/z over the whole run, so one peak's scatter
// can split across two tracks; switch to apex-centred clustering if that hurts training.
fn snap(scans: &mut [Scan], ppm: f64, min_points: usize) {
    let mut pts: Vec<(f64, u32, f32)> = Vec::new();
    for (j, s) in scans.iter_mut().enumerate() {
        pts.extend(s.peaks.drain(..).filter(|p| p.1 > 0.0).map(|(mz, i)| (mz, j as u32, i)));
    }
    pts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut i = 0;
    while i < pts.len() {
        let end = pts[i].0 * (1.0 + ppm * 1e-6);
        let j = i + pts[i..].partition_point(|x| x.0 <= end);
        let group = &mut pts[i..j];
        let int_sum: f64 = group.iter().map(|p| p.2 as f64).sum();
        let mz = group.iter().map(|p| p.0 * p.2 as f64).sum::<f64>() / int_sum;
        group.sort_unstable_by_key(|p| p.1);
        // Sum same-scan peaks, then keep runs of consecutive scans.
        let mut merged: Vec<(u32, f32)> = Vec::new();
        for p in group.iter() {
            match merged.last_mut() {
                Some(last) if last.0 == p.1 => last.1 += p.2,
                _ => merged.push((p.1, p.2)),
            }
        }
        let mut a = 0;
        while a < merged.len() {
            let mut b = a + 1;
            while b < merged.len() && merged[b].0 == merged[b - 1].0 + 1 {
                b += 1;
            }
            if b - a >= min_points {
                for &(s, int) in &merged[a..b] {
                    scans[s as usize].peaks.push((mz, int));
                }
            }
            a = b;
        }
        i = j;
    }
    // Groups were visited in ascending m/z, so every scan's peaks stay sorted.
}

#[derive(Debug, Clone, Deserialize)]
pub struct Query {
    pub precursor_id: String,
    pub mz: f64,
    pub charge: i32,
    /// Seconds.
    pub rt: f64,
}

#[derive(Debug, Clone)]
pub struct Params {
    /// Scans per trace (T).
    pub scans: usize,
    /// Maximum m/z width of one track in ppm; 0 on a snapped store (tracks are exact m/z values).
    pub ppm: f64,
    /// Minimum non-zero scans for a track to be kept in the window.
    pub min_points: usize,
}

#[derive(Debug, Default)]
pub struct Tracks {
    pub mz: Vec<f32>,
    /// Row-major `[track, scan]`.
    pub int: Vec<f32>,
}

/// The model input for one query precursor.
pub struct Row {
    pub query: Query,
    pub ms1_rt: Vec<f32>,
    pub ms1: Tracks,
    pub win_lo: Vec<f32>,
    pub win_hi: Vec<f32>,
    /// Row-major `[window, scan]`.
    pub ms2_rt: Vec<f32>,
    /// Window index of each MS2 track.
    pub ms2_win: Vec<u8>,
    pub ms2: Tracks,
}

pub fn quantize(x: f32) -> u16 {
    ((x.max(0.0) as f64 + 1.0).log2() * 1024.0).round().min(65535.0) as u16
}

pub fn dequantize(q: u16) -> f32 {
    ((q as f64 / 1024.0).exp2() - 1.0) as f32
}

/// The `n` scans closest to `rt`, shifted inwards at the run edges.
fn centred(scans: &[Scan], rt: f64, n: usize) -> &[Scan] {
    let n = n.min(scans.len());
    let start = scans
        .partition_point(|s| s.rt < rt)
        .saturating_sub(n / 2)
        .min(scans.len() - n);
    &scans[start..start + n]
}

/// Groups the centroids of `scans` within `[lo, hi]` into m/z tracks appended to `out`.
/// Returns the number of tracks added.
fn push_tracks(out: &mut Tracks, scans: &[Scan], lo: f64, hi: f64, p: &Params) -> usize {
    let mut pts: Vec<(f64, usize, f32)> = Vec::new();
    for (j, s) in scans.iter().enumerate() {
        let a = s.peaks.partition_point(|x| x.0 < lo);
        let b = s.peaks.partition_point(|x| x.0 <= hi);
        pts.extend(s.peaks[a..b].iter().filter(|x| x.1 > 0.0).map(|&(mz, i)| (mz, j, i)));
    }
    pts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let mut row = vec![0f32; scans.len()];
    let mut added = 0;
    let mut i = 0;
    while i < pts.len() {
        let end = pts[i].0 * (1.0 + p.ppm * 1e-6);
        let j = i + pts[i..].partition_point(|x| x.0 <= end);
        row.fill(0.0);
        let (mut mz_sum, mut int_sum) = (0.0, 0.0);
        for &(mz, s, int) in &pts[i..j] {
            row[s] += int;
            mz_sum += mz * int as f64;
            int_sum += int as f64;
        }
        if row.iter().filter(|&&x| x > 0.0).count() >= p.min_points {
            out.mz.push((mz_sum / int_sum) as f32);
            out.int.extend_from_slice(&row);
            added += 1;
        }
        i = j;
    }
    added
}

/// Assembles the trace window of one query. `None` when no DIA window covers it.
// ponytail: ion mobility is only used through the diaPASEF window scan ranges; add per-peak
// mobility once timsTOF training needs it.
pub fn extract(run: &Run, q: &Query, p: &Params) -> Option<Row> {
    let wins: Vec<&Window> = run
        .windows
        .iter()
        .filter(|w| w.lo <= q.mz && q.mz <= w.hi && w.scans.len() >= p.scans)
        .collect();
    if wins.is_empty() || run.ms1.len() < p.scans {
        return None;
    }
    let lo = wins.iter().map(|w| w.lo).fold(f64::INFINITY, f64::min) - MS1_MARGIN_TH;
    let hi = wins.iter().map(|w| w.hi).fold(f64::NEG_INFINITY, f64::max) + MS1_MARGIN_TH;

    let ms1 = centred(&run.ms1, q.rt, p.scans);
    let mut row = Row {
        query: q.clone(),
        ms1_rt: ms1.iter().map(|s| s.rt as f32).collect(),
        ms1: Tracks::default(),
        win_lo: Vec::new(),
        win_hi: Vec::new(),
        ms2_rt: Vec::new(),
        ms2_win: Vec::new(),
        ms2: Tracks::default(),
    };
    push_tracks(&mut row.ms1, ms1, lo, hi, p);
    for (i, w) in wins.iter().enumerate() {
        let scans = centred(&w.scans, q.rt, p.scans);
        row.win_lo.push(w.lo as f32);
        row.win_hi.push(w.hi as f32);
        row.ms2_rt.extend(scans.iter().map(|s| s.rt as f32));
        let n = push_tracks(&mut row.ms2, scans, 0.0, f64::INFINITY, p);
        row.ms2_win.extend(std::iter::repeat_n(i as u8, n));
    }
    Some(row)
}

fn item<T: ArrowPrimitiveType>() -> FieldRef {
    Arc::new(Field::new("item", T::DATA_TYPE, false))
}

fn list<T: ArrowPrimitiveType>(rows: &[Vec<T::Native>]) -> ArrayRef {
    let offsets = OffsetBuffer::from_lengths(rows.iter().map(Vec::len));
    let values = PrimitiveArray::<T>::from_iter_values(rows.iter().flatten().copied());
    Arc::new(ListArray::new(item::<T>(), offsets, Arc::new(values), None))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gaussian elution over 40 scans, apex at `apex`.
    fn elution(apex: f64, scale: f32) -> Vec<f32> {
        (0..40).map(|i| scale * (-((i as f64 - apex).powi(2)) / 8.0).exp() as f32).collect()
    }

    #[test]
    fn store_round_trip_and_window() {
        // Precursors A (500.0) and B (500.5) share one window and elute 4 scans apart.
        let (a, b) = (elution(18.0, 1e6), elution(22.0, 5e5));
        let rt = |i: usize| i as f64 * 2.0;
        let ms1 = (0..40)
            .map(|i| Scan::new(rt(i), vec![(500.0, a[i]), (500.5, b[i]), (900.0, 1e4)]))
            .collect();
        // 300.1/300.1001 are one fragment with m/z scatter; 450.0 is a single-scan noise spike.
        let scans = (0..40)
            .map(|i| {
                let noise = if i == 7 { 1e5 } else { 0.0 };
                let mz = if i % 2 == 0 { 300.1 } else { 300.1001 };
                Scan::new(rt(i) + 0.5, vec![(mz, a[i]), (400.2, b[i]), (450.0, noise)])
            })
            .collect();
        let mut run = Run::sorted(
            ms1,
            vec![
                Window { lo: 490.0, hi: 510.0, scans },
                Window { lo: 600.0, hi: 620.0, scans: Vec::new() },
            ],
        );
        run.snap_tracks(20.0, 2);
        assert_eq!(run.windows[0].scans[7].peaks.len(), 2, "noise spike dropped");

        let path = std::env::temp_dir().join("dquartic_store_test.parquet");
        run.write(&path, HashMap::new()).unwrap();
        let run = Run::load(&path).unwrap();
        assert_eq!((run.ms1.len(), run.windows.len()), (40, 1));

        let p = Params { scans: 16, ppm: 0.0, min_points: 3 };
        let q = Query { precursor_id: "A".into(), mz: 500.0, charge: 2, rt: rt(18) };
        let row = extract(&run, &q, &p).unwrap();
        // Centred on scan 18; the 900 m/z peak is outside the co-isolated MS1 range.
        assert_eq!(row.ms1_rt.len(), 16);
        assert_eq!(row.ms1_rt[8], rt(18) as f32);
        assert_eq!(row.ms1.mz, vec![500.0, 500.5]);
        assert_eq!(row.ms1.int.len(), 2 * 16);
        assert_eq!(row.ms2.mz.len(), 2);
        assert_eq!(row.ms2_win, vec![0, 0]);
        let apex = row.ms2.int[8];
        assert!((apex - 1e6).abs() / 1e6 < 7e-4, "{apex}");
        assert!(extract(&run, &Query { mz: 700.0, ..q.clone() }, &p).is_none());
        assert_eq!(dequantize(quantize(0.0)), 0.0);
    }
}
