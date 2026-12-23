//! The normalised training matrix: rows padded to a whole number of SIMD lanes, with the bias
//! column after the features, held as f32 rows in memory, in the row codec's compact layout in
//! memory, or in a spill file in that layout, and read back in passes.

use crate::learn::budget::{Budget, Reservation};
use crate::learn::codec::{normalised, RowCodec};
use crate::learn::norm::Norm;
use crate::learn::store::Store;
use crate::learn::RowId;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub struct Rows {
    pub data: RowData,
    pub nrows: usize,
    pub ncols: usize,
    pub stride: usize,
    _ram: Reservation,
}

pub enum RowData {
    Ram(Vec<f32>),
    /// Rows in memory in `RowCodec`'s compact layout, decoded as the spill file is read.
    Coded(Vec<u8>, Arc<RowCodec>),
    Spill(PathBuf, Arc<RowCodec>),
}

static ROWS_COUNTER: AtomicU64 = AtomicU64::new(0);

pub const LANES: usize = 8;

pub fn stride_for(ncols: usize) -> usize {
    ncols.div_ceil(LANES) * LANES
}

pub(crate) fn fill(
    store: &Store,
    norm: &Norm,
    idx: &[RowId],
    mut put: impl FnMut(usize, &[f32], &[f32]),
) {
    let nf = store.nfeat();
    let stride = stride_for(nf + 1);
    let mut buf = vec![0.0f32; stride];
    buf[nf] = 1.0;
    if idx.is_empty() {
        return;
    }
    if nf == 0 {
        for p in 0..idx.len() {
            put(p, &buf, &[]);
        }
        return;
    }
    let mut order: Vec<RowId> = (0..idx.len() as RowId).collect();
    order.sort_by_key(|&p| idx[p as usize]);
    let mut next = 0usize;
    store.for_each_block(|start, block| {
        let end = start + block.len() / nf;
        while next < order.len() && (idx[order[next] as usize] as usize) < end {
            let p = order[next] as usize;
            let r = idx[p] as usize - start;
            let src = &block[r * nf..(r + 1) * nf];
            for (((d, &x), &m), &sd) in buf[..nf]
                .iter_mut()
                .zip(src)
                .zip(&norm.mean)
                .zip(&norm.inv_sd)
            {
                *d = normalised(x, m, sd);
            }
            put(p, &buf, src);
            next += 1;
        }
    });
    assert_eq!(
        next,
        order.len(),
        "learn::matrix::fill: row {} not in a store of {} rows",
        idx[order[next.min(order.len() - 1)] as usize],
        store.len()
    );
}

impl Rows {
    pub fn gather(store: &Store, norm: &Norm, idx: &[RowId]) -> Rows {
        let ncols = store.nfeat() + 1;
        let stride = stride_for(ncols);
        let mut data = vec![0.0f32; idx.len() * stride];
        fill(store, norm, idx, |p, row, _| {
            data[p * stride..(p + 1) * stride].copy_from_slice(row)
        });
        Rows {
            data: RowData::Ram(data),
            nrows: idx.len(),
            ncols,
            stride,
            _ram: Reservation::none(),
        }
    }

    pub fn bytes_for(nrows: usize, nfeat: usize) -> u64 {
        (nrows * stride_for(nfeat + 1) * 4) as u64
    }

    pub fn all_in_ram(store: &Store, norm: &Norm, budget: &Arc<Budget>, keep: u64) -> Option<Rows> {
        let nf = store.nfeat();
        let ncols = nf + 1;
        let stride = stride_for(ncols);
        let n = store.len();
        if nf == 0 || n == 0 {
            return None;
        }
        let bytes = Rows::bytes_for(n, nf);
        let mut ram = Reservation::none();
        if !ram.grow(budget, bytes, keep) {
            return None;
        }
        let mut data = vec![0.0f32; n * stride];
        let br = store.block_rows();
        let parts: Vec<std::sync::Mutex<&mut [f32]>> = data
            .chunks_mut(br * stride)
            .map(std::sync::Mutex::new)
            .collect();
        store.par_for_each_block(|start, block| {
            let mut dst = parts[start / br].lock().expect("rows block lock");
            for (out, src) in dst.chunks_exact_mut(stride).zip(block.chunks_exact(nf)) {
                for (((d, &x), &m), &sd) in out[..nf]
                    .iter_mut()
                    .zip(src)
                    .zip(&norm.mean)
                    .zip(&norm.inv_sd)
                {
                    *d = ((f64::from(x) - m) * sd) as f32;
                }
                out[nf] = 1.0;
            }
        });
        drop(parts);
        Some(Rows {
            data: RowData::Ram(data),
            nrows: n,
            ncols,
            stride,
            _ram: ram,
        })
    }

    /// The normalised rows `idx` of `store`: in memory when the budget holds them, else in a
    /// spill file written in `codec`'s layout.
    pub fn gather_within(
        store: &Store,
        norm: &Norm,
        idx: &[RowId],
        budget: &Arc<Budget>,
        codec: &Arc<RowCodec>,
    ) -> Result<Rows, String> {
        let ncols = store.nfeat() + 1;
        let stride = stride_for(ncols);
        let bytes = (idx.len() * stride * 4) as u64;
        if let Some(ram) = Reservation::take(budget, bytes) {
            let mut rows = Rows::gather(store, norm, idx);
            rows._ram = ram;
            return Ok(rows);
        }
        let width = codec.width();
        if let Some(ram) = Reservation::take(budget, (idx.len() * width) as u64) {
            let mut data = vec![0u8; idx.len() * width];
            fill(store, norm, idx, |p, row, raw| {
                codec.encode(raw, row, &mut data[p * width..(p + 1) * width]);
            });
            return Ok(Rows {
                data: RowData::Coded(data, codec.clone()),
                nrows: idx.len(),
                ncols,
                stride,
                _ram: ram,
            });
        }
        let k = ROWS_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = budget
            .spill_dir()
            .join(format!("rescore-{}-{}.rows", std::process::id(), k));
        let rows = Rows {
            data: RowData::Spill(path.clone(), codec.clone()),
            nrows: idx.len(),
            ncols,
            stride,
            _ram: Reservation::none(),
        };
        let file = File::create(&path)
            .map_err(|e| format!("create spill file {}: {e}", path.display()))?;
        let width = codec.width() as u64;
        file.set_len(idx.len() as u64 * width)
            .map_err(|e| format!("size spill file {}: {e}", path.display()))?;
        let mut file = BufWriter::with_capacity(8 << 20, file);
        let mut at = 0u64;
        let mut bytes_row = vec![0u8; codec.width()];
        let mut failed = None;
        fill(store, norm, idx, |p, row, raw| {
            if failed.is_some() {
                return;
            }
            codec.encode(raw, row, &mut bytes_row);
            let to = p as u64 * width;
            let res = if to == at {
                Ok(0)
            } else {
                file.seek(SeekFrom::Start(to))
            }
            .and_then(|_| file.write_all(&bytes_row));
            at = to + width;
            if let Err(e) = res {
                failed = Some(e);
            }
        });
        if let Some(e) = failed.or_else(|| file.flush().err()) {
            return Err(format!("write spill file {}: {e}", path.display()));
        }
        Ok(rows)
    }

    pub fn from_dense(data: Vec<f64>, nrows: usize, ncols: usize) -> Rows {
        assert_eq!(data.len(), nrows * ncols);
        let stride = stride_for(ncols);
        let mut out = vec![0.0f32; nrows * stride];
        for (dst, src) in out
            .chunks_exact_mut(stride)
            .zip(data.chunks_exact(ncols.max(1)))
        {
            for (d, &v) in dst.iter_mut().zip(src) {
                *d = v as f32;
            }
        }
        Rows {
            data: RowData::Ram(out),
            nrows,
            ncols,
            stride,
            _ram: Reservation::none(),
        }
    }

    /// Whether the rows are only reachable through a pass (spilled to disk or held compact in
    /// memory), not as `f32` slices.
    pub fn is_spilled(&self) -> bool {
        !matches!(self.data, RowData::Ram(_))
    }

    /// Whether the rows are spilled to disk, not held in memory in any layout.
    pub fn on_disk(&self) -> bool {
        matches!(self.data, RowData::Spill(..))
    }

    pub fn row(&self, i: usize) -> &[f32] {
        match &self.data {
            RowData::Ram(v) => &v[i * self.stride..(i + 1) * self.stride],
            RowData::Spill(..) | RowData::Coded(..) => {
                panic!("Rows::row: the rows are spilled or compact; use a scan")
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn scan(&self, ids: &[usize], mut f: impl FnMut(usize, &[f32])) {
        match &self.data {
            RowData::Ram(_) => {
                for (k, &i) in ids.iter().enumerate() {
                    f(k, self.row(i));
                }
            }
            RowData::Coded(data, codec) => decode_rows(data, codec, ids, f),
            RowData::Spill(path, codec) => {
                let file = File::open(path).expect("open rows spill file");
                read_rows(&file, codec, ids, f);
            }
        }
    }
}

/// Calls `f(j, row)` for each row `ids[j]` of compact rows held in memory in `codec`'s layout.
pub fn decode_rows(data: &[u8], codec: &RowCodec, ids: &[usize], mut f: impl FnMut(usize, &[f32])) {
    let width = codec.width();
    let mut vals = codec.blank();
    for (j, &i) in ids.iter().enumerate() {
        codec.decode(&data[i * width..(i + 1) * width], &mut vals);
        f(j, &vals);
    }
}

/// Rows at most this many bytes apart are read with one `pread`, the bytes between them
/// included: reading them costs less than another call.
const READ_GAP_BYTES: usize = 64 << 10;

/// Bytes one `pread` of spilled rows reads at most.
const READ_SPAN_BYTES: usize = 4 << 20;

/// Calls `f(j, row)` for each row `ids[j]` of a spilled row file in `codec`'s layout, in
/// order. `ids` must not decrease; nearby rows are read together with positioned reads, so
/// several threads can read one file at once.
pub fn read_rows(file: &File, codec: &RowCodec, ids: &[usize], mut f: impl FnMut(usize, &[f32])) {
    use crate::learn::pread::ReadAt;
    let width = codec.width();
    let span_rows = (READ_SPAN_BYTES / width.max(1)).max(1);
    let gap_rows = (READ_GAP_BYTES / width.max(1)).max(1);
    let mut bytes: Vec<u8> = Vec::new();
    let mut vals = codec.blank();
    let mut a = 0usize;
    while a < ids.len() {
        let lo = ids[a];
        let mut b = a + 1;
        while b < ids.len() {
            assert!(ids[b] >= ids[b - 1], "learn::matrix::read_rows: ids must not decrease");
            if ids[b] - ids[b - 1] > gap_rows || ids[b] - lo >= span_rows {
                break;
            }
            b += 1;
        }
        let hi = ids[b - 1] + 1;
        bytes.resize((hi - lo) * width, 0);
        file.read_exact_at(&mut bytes, (lo * width) as u64)
            .expect("read rows spill file");
        for (j, &i) in ids.iter().enumerate().take(b).skip(a) {
            codec.decode(&bytes[(i - lo) * width..(i - lo + 1) * width], &mut vals);
            f(j, &vals);
        }
        a = b;
    }
}

impl Drop for Rows {
    fn drop(&mut self) {
        if let RowData::Spill(p, _) = &self.data {
            let _ = std::fs::remove_file(p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spilled_scan_repeats_a_row_as_the_ram_scan_does() {
        let dir = tempfile::tempdir().unwrap();
        let unlimited = Budget::new(u64::MAX, dir.path());
        let mut b = crate::learn::store::StoreBuilder::new(3, &unlimited);
        for r in 0..6 {
            b.push_row(&[r as f32, 2.0 * r as f32, 0.5]).unwrap();
        }
        let store = b.finish().unwrap();
        let norm = Norm {
            mean: vec![0.0; 3],
            inv_sd: vec![1.0; 3],
        };
        let all: Vec<RowId> = (0..6).collect();
        let ram = Rows::gather(&store, &norm, &all);
        let codec = Arc::new(RowCodec::scan(&store, &norm, ram.stride));
        let spilled = Rows::gather_within(
            &store,
            &norm,
            &all,
            &Budget::new(0, dir.path()),
            &codec,
        )
        .unwrap();
        assert!(spilled.is_spilled());
        let ids = [0, 0, 1, 3, 3, 3, 5];
        let collect = |rows: &Rows| {
            let mut v = Vec::new();
            rows.scan(&ids, |k, row| v.push((k, row.to_vec())));
            v
        };
        assert_eq!(collect(&spilled), collect(&ram));
        assert_eq!(collect(&ram).len(), ids.len());
    }
}
