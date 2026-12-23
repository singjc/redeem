use crate::io::pin::RowMeta;
use crate::stats::tdc::order_key64;
use crate::RowId;
use rayon::prelude::*;

pub use crate::stats::tdc::{descending_order, mix_max_q, tdc_cut, tdc_q};

pub fn count_at(q: &[f64], is_decoy: &[bool], fdr: f64) -> usize {
    q.iter()
        .zip(is_decoy)
        .filter(|&(&q, &d)| !d && q < fdr)
        .count()
}

pub fn training_sets(q: &[f64], is_decoy: &[bool], fdr: f64) -> (Vec<usize>, Vec<usize>) {
    let mut positives = Vec::new();
    let mut negatives = Vec::new();
    for (i, (&qi, &d)) in q.iter().zip(is_decoy).enumerate() {
        if d {
            negatives.push(i);
        } else if qi <= fdr {
            positives.push(i);
        }
    }
    (positives, negatives)
}

pub fn tdc_winners<F>(meta: &[RowMeta], scores: &[f64], psm_id: F) -> Result<Vec<usize>, String>
where
    F: Fn(usize) -> Result<String, String> + Sync,
{
    let (start, by_file) = rows_by_file(meta);
    let per_file: Vec<Vec<usize>> = start
        .par_windows(2)
        .map(|w| file_winners(meta, scores, &by_file[w[0]..w[1]], &psm_id))
        .collect::<Result<_, _>>()?;
    drop(by_file);
    let mut out: Vec<usize> = per_file.concat();
    out.par_sort_unstable();
    Ok(out)
}

/// The rows of `meta` grouped by file, in row order within a file (a counting sort), and
/// where each file's rows start.
fn rows_by_file(meta: &[RowMeta]) -> (Vec<usize>, Vec<RowId>) {
    let nfiles = meta
        .par_iter()
        .map(|m| m.file as usize + 1)
        .max()
        .unwrap_or(0);
    let mut start = vec![0usize; nfiles + 1];
    for m in meta {
        start[m.file as usize + 1] += 1;
    }
    for f in 0..nfiles {
        start[f + 1] += start[f];
    }
    let mut next = start.clone();
    let mut by_file: Vec<RowId> = vec![0; meta.len()];
    for (i, m) in meta.iter().enumerate() {
        let f = m.file as usize;
        by_file[next[f]] = i as RowId;
        next[f] += 1;
    }
    (start, by_file)
}

/// The target-decoy competition winners among `rows`, the rows of one file: per scan and
/// experimental mass, the best score, then a decoy over a target, then the smallest PSM id.
fn file_winners<F>(
    meta: &[RowMeta],
    scores: &[f64],
    rows: &[RowId],
    psm_id: &F,
) -> Result<Vec<usize>, String>
where
    F: Fn(usize) -> Result<String, String> + Sync,
{
    let mut keyed: Vec<(u64, u64, u64, i8, usize)> = rows
        .iter()
        .map(|&r| {
            let i = r as usize;
            let m = &meta[i];
            (
                m.scan,
                order_key64(m.exp_mass + 0.0),
                !order_key64(scores[i] + 0.0),
                m.label,
                i,
            )
        })
        .collect();
    keyed.par_sort_unstable();
    let mut out = Vec::new();
    for group in keyed.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
        let tied = group
            .iter()
            .take_while(|k| (k.2, k.3) == (group[0].2, group[0].3))
            .count();
        let mut best = group[0].4;
        if tied > 1 {
            let mut best_id = psm_id(best)?;
            for k in &group[1..tied] {
                let id = psm_id(k.4)?;
                if id < best_id {
                    best = k.4;
                    best_id = id;
                }
            }
        }
        out.push(best);
    }
    Ok(out)
}

pub(crate) fn psm_order<F>(
    meta: &[RowMeta],
    rows: &[usize],
    scores: &[f64],
    psm_id: F,
) -> Result<Vec<usize>, String>
where
    F: Fn(usize) -> Result<String, String>,
{
    let key = |k: usize| {
        let m = &meta[rows[k]];
        (
            !order_key64(scores[k] + 0.0),
            !m.scan,
            !order_key64(m.exp_mass + 0.0),
            -m.label,
            !m.file,
        )
    };
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.par_sort_unstable_by(|&a, &b| key(a).cmp(&key(b)).then(rows[b].cmp(&rows[a])));
    let mut start = 0usize;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && key(order[end]) == key(order[start]) {
            end += 1;
        }
        if end - start > 1 {
            let mut run: Vec<(String, usize)> = order[start..end]
                .iter()
                .map(|&k| psm_id(rows[k]).map(|id| (id, k)))
                .collect::<Result<_, _>>()?;
            run.sort_by(|a, b| b.0.cmp(&a.0).then(rows[b.1].cmp(&rows[a.1])));
            for (slot, (_, k)) in order[start..end].iter_mut().zip(run) {
                *slot = k;
            }
        }
        start = end;
    }
    Ok(order)
}
