//! Precursor-centred trace extraction from raw DIA runs.
//!
//! For each query precursor (m/z, charge, RT) we take `scans` consecutive MS1 scans and, for
//! every DIA window whose isolation range covers the precursor, `scans` consecutive MS2 scans
//! around the query RT. Centroids in those scans are grouped into m/z tracks, each holding one
//! intensity per scan. MS1 tracks span the co-isolated m/z range (union of the covering windows
//! plus [`MS1_MARGIN_TH`]), so competing precursors are kept. MS2 tracks span every fragment.
//!
//! Output is one zstd Parquet row per query (format version [`FORMAT`]):
//!
//! | column | type | shape |
//! |---|---|---|
//! | `precursor_id`, `mz`, `charge`, `rt` | scalars | query, `rt` in seconds |
//! | `ms1_rt` | list<f32> | `[T]` |
//! | `ms1_mz` | list<f32> | `[N1]` track centroid m/z |
//! | `ms1_int` | list<u16> | `[N1 * T]` row-major `[track, scan]` |
//! | `ms2_win_lo`, `ms2_win_hi` | list<f32> | `[W]` covering isolation windows |
//! | `ms2_rt` | list<f32> | `[W * T]` row-major `[window, scan]` |
//! | `ms2_win` | list<u8> | `[N2]` window index of each track |
//! | `ms2_mz` | list<f32> | `[N2]` |
//! | `ms2_int` | list<u16> | `[N2 * T]` |
//!
//! Intensities are stored as `q = round(log2(1 + I) * 1024)`; decode with `2^(q / 1024) - 1`
//! (relative error below 0.07 %). Zeros stay zero, so the dense matrices compress to almost
//! nothing where tracks are absent.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use andes_input::{MzMLReader, SciexReader, Spectrum, ThermoRawReader, TimsTofReader};
use anyhow::{Context, Result};
use arrow::array::{ArrayRef, Float32Array, Float64Array, Int32Array, ListArray, PrimitiveArray, StringArray};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{
    ArrowPrimitiveType, DataType, Field, FieldRef, Float32Type, Schema, SchemaRef, UInt16Type,
    UInt8Type,
};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use serde::Deserialize;

pub const FORMAT: &str = "1";
/// Extra m/z kept on each side of the co-isolated range for MS1 (covers M-1 isotopes at z = 1).
pub const MS1_MARGIN_TH: f64 = 1.1;
/// Queries per Parquet row group.
pub const ROW_GROUP: usize = 1024;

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

        let mut ms1: Vec<Scan> = ms1.into_iter().map(|s| Scan::new(s.rt, s.peaks)).collect();
        ms1.sort_by(|a, b| a.rt.total_cmp(&b.rt));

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
        let mut windows: Vec<Window> = windows.into_values().collect();
        for w in &mut windows {
            w.scans.sort_by(|a, b| a.rt.total_cmp(&b.rt));
        }
        windows.sort_by(|a, b| a.lo.total_cmp(&b.lo));
        Ok(Self { ms1, windows })
    }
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
    /// Maximum m/z width of one track, in ppm.
    pub ppm: f64,
    /// Minimum non-zero scans for a track to be kept.
    pub min_points: usize,
}

#[derive(Debug, Default)]
pub struct Tracks {
    pub mz: Vec<f32>,
    /// Quantized, row-major `[track, scan]`.
    pub int: Vec<u16>,
}

pub struct Row {
    pub query: Query,
    pub ms1_rt: Vec<f32>,
    pub ms1: Tracks,
    pub win_lo: Vec<f32>,
    pub win_hi: Vec<f32>,
    pub ms2_rt: Vec<f32>,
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
// ponytail: greedy tracks anchored at their lowest m/z, so one peak's scatter can split in two;
// switch to apex-centred clustering if that shows up in training.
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
            out.int.extend(row.iter().map(|&x| quantize(x)));
            added += 1;
        }
        i = j;
    }
    added
}

/// Extracts the trace window of one query. `None` when no DIA window covers it.
// ponytail: ion mobility is only used through the diaPASEF window scan ranges; add per-peak
// mobility filtering once timsTOF training needs it.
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

fn list_field<T: ArrowPrimitiveType>(name: &str) -> Field {
    Field::new(name, DataType::List(item::<T>()), false)
}

fn list<'a, T: ArrowPrimitiveType>(
    cols: impl Iterator<Item = &'a [T::Native]> + Clone,
) -> ArrayRef {
    let offsets = OffsetBuffer::from_lengths(cols.clone().map(<[_]>::len));
    let values = PrimitiveArray::<T>::from_iter_values(cols.flatten().copied());
    Arc::new(ListArray::new(item::<T>(), offsets, Arc::new(values), None))
}

/// Parquet writer for extracted rows.
pub struct Writer {
    inner: ArrowWriter<File>,
    schema: SchemaRef,
}

impl Writer {
    pub fn create(path: &Path, metadata: HashMap<String, String>) -> Result<Self> {
        let mut metadata = metadata;
        metadata.insert("dquartic_format".into(), FORMAT.into());
        metadata.insert("dquartic_intensity".into(), "u16 q, I = 2^(q/1024) - 1".into());
        let schema = Arc::new(Schema::new_with_metadata(
            vec![
                Field::new("precursor_id", DataType::Utf8, false),
                Field::new("mz", DataType::Float64, false),
                Field::new("charge", DataType::Int32, false),
                Field::new("rt", DataType::Float32, false),
                list_field::<Float32Type>("ms1_rt"),
                list_field::<Float32Type>("ms1_mz"),
                list_field::<UInt16Type>("ms1_int"),
                list_field::<Float32Type>("ms2_win_lo"),
                list_field::<Float32Type>("ms2_win_hi"),
                list_field::<Float32Type>("ms2_rt"),
                list_field::<UInt8Type>("ms2_win"),
                list_field::<Float32Type>("ms2_mz"),
                list_field::<UInt16Type>("ms2_int"),
            ],
            metadata,
        ));
        let props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?))
            .set_max_row_group_row_count(Some(ROW_GROUP))
            .build();
        let file = File::create(path).with_context(|| format!("create {}", path.display()))?;
        let inner = ArrowWriter::try_new(file, schema.clone(), Some(props))?;
        Ok(Self { inner, schema })
    }

    pub fn write(&mut self, rows: &[Row]) -> Result<()> {
        let r = rows.iter();
        let cols: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from_iter_values(r.clone().map(|r| &r.query.precursor_id))),
            Arc::new(Float64Array::from_iter_values(r.clone().map(|r| r.query.mz))),
            Arc::new(Int32Array::from_iter_values(r.clone().map(|r| r.query.charge))),
            Arc::new(Float32Array::from_iter_values(r.clone().map(|r| r.query.rt as f32))),
            list::<Float32Type>(r.clone().map(|r| r.ms1_rt.as_slice())),
            list::<Float32Type>(r.clone().map(|r| r.ms1.mz.as_slice())),
            list::<UInt16Type>(r.clone().map(|r| r.ms1.int.as_slice())),
            list::<Float32Type>(r.clone().map(|r| r.win_lo.as_slice())),
            list::<Float32Type>(r.clone().map(|r| r.win_hi.as_slice())),
            list::<Float32Type>(r.clone().map(|r| r.ms2_rt.as_slice())),
            list::<UInt8Type>(r.clone().map(|r| r.ms2_win.as_slice())),
            list::<Float32Type>(r.clone().map(|r| r.ms2.mz.as_slice())),
            list::<UInt16Type>(r.clone().map(|r| r.ms2.int.as_slice())),
        ];
        self.inner.write(&RecordBatch::try_new(self.schema.clone(), cols)?)?;
        Ok(())
    }

    pub fn close(self) -> Result<()> {
        self.inner.close()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parquet::file::reader::{FileReader, SerializedFileReader};

    /// Gaussian elution over 40 scans, apex at `apex`.
    fn elution(apex: f64, scale: f32) -> Vec<f32> {
        (0..40).map(|i| scale * (-((i as f64 - apex).powi(2)) / 8.0).exp() as f32).collect()
    }

    #[test]
    fn two_coeluting_precursors() {
        // Precursors A (500.0) and B (500.5) share one window and elute 4 scans apart.
        let (a, b) = (elution(18.0, 1e6), elution(22.0, 5e5));
        let rt = |i: usize| i as f64 * 2.0;
        let ms1 = (0..40)
            .map(|i| Scan::new(rt(i), vec![(500.0, a[i]), (500.5, b[i]), (900.0, 1e4)]))
            .collect();
        let scans = (0..40)
            .map(|i| Scan::new(rt(i) + 0.5, vec![(300.1, a[i]), (300.1001, 1.0), (400.2, b[i])]))
            .collect();
        let run = Run {
            ms1,
            windows: vec![
                Window { lo: 490.0, hi: 510.0, scans },
                Window { lo: 600.0, hi: 620.0, scans: Vec::new() },
            ],
        };
        let p = Params { scans: 16, ppm: 20.0, min_points: 3 };
        let q = Query { precursor_id: "A".into(), mz: 500.0, charge: 2, rt: rt(18) };
        let row = extract(&run, &q, &p).unwrap();

        // Centred on scan 18; the 900 m/z peak is outside the co-isolated MS1 range.
        assert_eq!(row.ms1_rt.len(), 16);
        assert_eq!(row.ms1_rt[8], rt(18) as f32);
        assert_eq!(row.ms1.mz, vec![500.0, 500.5]);
        assert_eq!(row.ms1.int.len(), 2 * 16);
        // 300.1 and 300.1001 merge into one track; 400.2 is the other.
        assert_eq!(row.ms2.mz.len(), 2);
        assert_eq!(row.ms2_win, vec![0, 0]);
        assert_eq!(row.ms2_rt.len(), 16);
        let apex = dequantize(row.ms2.int[8]);
        assert!((apex - (1e6 + 1.0)).abs() / 1e6 < 7e-4, "{apex}");
        assert!(extract(&run, &Query { mz: 700.0, ..q.clone() }, &p).is_none());
        assert_eq!(dequantize(quantize(0.0)), 0.0);

        let path = std::env::temp_dir().join("dquartic_extract_test.parquet");
        let mut w = Writer::create(&path, HashMap::new()).unwrap();
        w.write(&[row]).unwrap();
        w.close().unwrap();
        let r = SerializedFileReader::new(File::open(&path).unwrap()).unwrap();
        assert_eq!(r.metadata().file_metadata().num_rows(), 1);
        assert_eq!(r.metadata().file_metadata().schema_descr().num_columns(), 13);
    }
}
