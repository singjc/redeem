//! Dump v3 stems (memory-mapped) and host batches for the v5 model.

use anyhow::{bail, Context, Result};
use half::f16;
use memmap2::Mmap;
use rand::seq::SliceRandom;
use rand::Rng;
use serde::Deserialize;
use std::fs::File;
use std::path::{Path, PathBuf};

use super::{CH, EDGE, IMB, ISO, K, KN, SCAL, T, TIM, TMETA, TOK, WMETA};

const FRAG: usize = 2 * K * T;
const MS1: usize = 2 * ISO * T;
const IMV: usize = TOK * IMB;
const RT: usize = 2 * T;
const NBRF: usize = KN * EDGE;

#[derive(Deserialize)]
struct Meta {
    n: usize,
    #[serde(rename = "K")]
    k: usize,
    #[serde(rename = "T")]
    t: usize,
}

fn map(path: &Path) -> Result<Mmap> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    // SAFETY: dump files are written once before training and never modified while mapped.
    Ok(unsafe { Mmap::map(&f)? })
}

/// One dumped run pass.
pub struct Stem {
    pub path: PathBuf,
    pub n: usize,
    pub(crate) frag: Mmap,
    pub(crate) ms1: Mmap,
    pub(crate) im: Mmap,
    pub(crate) rt: Mmap,
    wmeta: Mmap,
    nbrf: Mmap,
    pub nbr: Vec<i32>,
    pub label: Vec<i8>,
    /// Per row: precursor code, pair, decoy, context.
    pub wid: Vec<[i64; 4]>,
}

#[inline]
pub(crate) fn h(m: &Mmap, i: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([m[2 * i], m[2 * i + 1]])).to_f32()
}

impl Stem {
    pub fn open(stem: &str) -> Result<Self> {
        let p = |ext: &str| PathBuf::from(format!("{stem}.{ext}"));
        let meta: Meta = serde_json::from_slice(&std::fs::read(p("v3.json"))?)?;
        if meta.k != K || meta.t != T {
            bail!("{stem}: K={} T={} (expected {K}, {T})", meta.k, meta.t);
        }
        let n = meta.n;
        let s = Self {
            path: PathBuf::from(stem),
            n,
            frag: map(&p("frag.f16"))?,
            ms1: map(&p("ms1.f16"))?,
            im: map(&p("im.f16"))?,
            rt: map(&p("rt.f16"))?,
            wmeta: map(&p("wmeta.f32"))?,
            nbrf: map(&p("nbrf.f16"))?,
            nbr: std::fs::read(p("nbr.i32"))?
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            label: std::fs::read(p("label.i8"))?.into_iter().map(|b| b as i8).collect(),
            wid: std::fs::read(p("wid.i64"))?
                .chunks_exact(32)
                .map(|c| {
                    let g = |j: usize| i64::from_le_bytes(c[8 * j..8 * j + 8].try_into().unwrap());
                    [g(0), g(1), g(2), g(3)]
                })
                .collect(),
        };
        let checks = [
            (s.frag.len(), 2 * FRAG * n),
            (s.ms1.len(), 2 * MS1 * n),
            (s.im.len(), 2 * IMV * n),
            (s.rt.len(), 2 * RT * n),
            (s.wmeta.len(), 4 * WMETA * n),
            (s.nbrf.len(), 2 * NBRF * n),
            (s.nbr.len(), KN * n),
            (s.label.len(), n),
            (s.wid.len(), n),
        ];
        for (i, (got, want)) in checks.iter().enumerate() {
            if got != want {
                bail!("{stem}: file {i} has {got} values, expected {want}");
            }
        }
        Ok(s)
    }

    pub(crate) fn wmeta(&self, row: usize, c: usize) -> f32 {
        let i = 4 * (row * WMETA + c);
        f32::from_le_bytes(self.wmeta[i..i + 4].try_into().unwrap())
    }

    pub fn neighbours(&self, row: usize) -> &[i32] {
        &self.nbr[row * KN..(row + 1) * KN]
    }

    pub fn edge(&self, row: usize, k: usize, e: usize) -> f32 {
        h(&self.nbrf, (row * KN + k) * EDGE + e)
    }
}

/// Encoder inputs of W windows (row-major host buffers).
#[derive(Default)]
pub struct Enc {
    pub w: usize,
    /// `[W, TOK, CH, T]`
    pub tok: Vec<f32>,
    /// `[W, TOK, TMETA]`
    pub meta: Vec<f32>,
    /// `[W, TOK, TIM]`
    pub im: Vec<f32>,
    /// `[W, SCAL]`
    pub scal: Vec<f32>,
    /// `[W, TOK + 1]` additive attention bias per key (CLS first).
    pub bias: Vec<f32>,
    /// Self-supervised targets (pretraining only): `[W, K, T]` linear intensity and its mask, `[W, K]` swapped flags,
    /// `[W, K]` library share and `[W]` hidden-library flags.
    pub recon: Vec<f32>,
    pub recon_mask: Vec<f32>,
    pub swapped: Vec<f32>,
    pub lib: Vec<f32>,
    pub lib_hidden: Vec<f32>,
}

/// Augmentation of pretraining batches.
#[derive(Clone, Copy)]
pub struct Ssl {
    pub mask: f32,
    pub swap: f32,
    pub hide_lib: f32,
}

impl Enc {
    fn with_capacity(w: usize) -> Self {
        Self {
            w,
            tok: vec![0.0; w * TOK * CH * T],
            meta: vec![0.0; w * TOK * TMETA],
            im: vec![0.0; w * TOK * TIM],
            scal: vec![0.0; w * SCAL],
            bias: vec![0.0; w * (TOK + 1)],
            recon: vec![0.0; w * K * T],
            recon_mask: vec![0.0; w * K * T],
            swapped: vec![0.0; w * K],
            lib: vec![0.0; w * K],
            lib_hidden: vec![0.0; w],
        }
    }

    fn set(&mut self, i: usize, s: &Stem, row: usize) {
        let tb = i * TOK * CH * T;
        let tk = |tok: usize, ch: usize, slot: usize| tb + (tok * CH + ch) * T + slot;
        let fb = row * FRAG;
        let mb = row * MS1;
        let rb = row * RT;
        let fmz = |c: usize| s.wmeta(row, 22 + c);
        let present = |c: usize| fmz(c) > 0.0;
        // Fragment traces relative to the window's most intense fragment cell.
        let mut maxlog_f = 0.0f32;
        for c in 0..K {
            for t in 0..T {
                maxlog_f = maxlog_f.max(h(&s.frag, fb + c * T + t));
            }
        }
        let mut maxlog_m = 0.0f32;
        for c in 0..ISO {
            for t in 0..T {
                maxlog_m = maxlog_m.max(h(&s.ms1, mb + c * T + t));
            }
        }
        let fill = |tok: &mut Vec<f32>, token: usize, l: f32, ppm: f32, maxlog: f32, rt: f32, slot: usize| {
            let lin = if maxlog > 0.0 { l.exp_m1() / maxlog.exp_m1() } else { 0.0 };
            let logrel = if l > 0.0 { ((l - maxlog).clamp(-10.0, 0.0)) / 10.0 + 1.0 } else { 0.0 };
            tok[tk(token, 0, slot)] = lin;
            tok[tk(token, 1, slot)] = logrel;
            tok[tk(token, 2, slot)] = if l > 0.0 { ppm } else { 0.0 };
            tok[tk(token, 3, slot)] = if rt.is_finite() { 1.0 } else { 0.0 };
            tok[tk(token, 4, slot)] = if rt.is_finite() { rt / 10.0 } else { 0.0 };
        };
        for c in 0..K {
            if !present(c) {
                continue;
            }
            for t in 0..T {
                let rt = h(&s.rt, rb + t);
                fill(&mut self.tok, c, h(&s.frag, fb + c * T + t), h(&s.frag, fb + K * T + c * T + t), maxlog_f, rt, t);
            }
        }
        let charge = s.wmeta(row, 2);
        for c in 0..ISO {
            if charge <= 0.0 {
                continue;
            }
            for t in 0..T {
                let rt = h(&s.rt, rb + T + t);
                fill(&mut self.tok, K + c, h(&s.ms1, mb + c * T + t), h(&s.ms1, mb + ISO * T + c * T + t), maxlog_m, rt, t);
            }
        }
        // Mobility profiles: shape and log total.
        for tok in 0..TOK {
            let mut p = [0.0f32; IMB];
            let mut sum = 0.0;
            for (q, v) in p.iter_mut().enumerate() {
                *v = h(&s.im, row * IMV + tok * IMB + q).exp_m1().max(0.0);
                sum += *v;
            }
            let o = (i * TOK + tok) * TIM;
            if sum > 0.0 {
                for q in 0..IMB {
                    self.im[o + q] = p[q] / sum;
                }
            }
            self.im[o + IMB] = sum.ln_1p() / 10.0;
        }
        // Token metadata and the library attention bias.
        let lib_total: f32 = (0..K).filter(|&c| present(c)).map(|c| s.wmeta(row, 10 + c).max(0.0)).sum();
        let n_present = (0..K).filter(|&c| present(c)).count().max(1) as f32;
        let bb = i * (TOK + 1);
        for c in 0..K {
            let o = (i * TOK + c) * TMETA;
            if !present(c) {
                self.bias[bb + 1 + c] = -1e4;
                continue;
            }
            let lib = s.wmeta(row, 10 + c).max(0.0);
            let share = if lib_total > 0.0 { lib / lib_total } else { 1.0 / n_present };
            self.meta[o] = lib;
            self.meta[o + 1] = fmz(c);
            self.meta[o + 2] = s.wmeta(row, 34 + c);
            self.meta[o + 3] = 1.0;
            self.meta[o + 4] = 1.0;
            self.bias[bb + 1 + c] = (share + 1e-3).ln();
            self.lib[i * K + c] = share;
        }
        for c in 0..ISO {
            let o = (i * TOK + K + c) * TMETA;
            self.meta[o + 3] = if charge > 0.0 { 1.0 } else { 0.0 };
            self.meta[o + 5 + c] = 1.0;
            self.bias[bb + 1 + K + c] = if charge > 0.0 { 0.0 } else { -1e4 };
        }
        let sc = i * SCAL;
        for c in 0..10 {
            self.scal[sc + c] = s.wmeta(row, c);
        }
        self.scal[sc + 10] = maxlog_f / 20.0;
        self.scal[sc + 11] = maxlog_m / 20.0;
        self.scal[sc + 12] = s.wmeta(row, 46);
    }

    /// Encoder inputs of `rows` (pairs of stem index and row).
    pub fn build(stems: &[Stem], rows: &[(usize, usize)], ssl: Option<Ssl>, rng: &mut impl Rng) -> Self {
        let mut e = Self::with_capacity(rows.len());
        for (i, &(s, r)) in rows.iter().enumerate() {
            e.set(i, &stems[s], r);
        }
        if let Some(a) = ssl {
            e.augment(a, rng);
        }
        e
    }

    fn present(&self, i: usize, c: usize) -> bool {
        self.meta[(i * TOK + c) * TMETA + 3] > 0.0
    }

    fn augment(&mut self, a: Ssl, rng: &mut impl Rng) {
        let w = self.w;
        let at = |i: usize, tok: usize, ch: usize, t: usize| ((i * TOK + tok) * CH + ch) * T + t;
        // Fragment swap: shape-only (the donor trace is scaled to the replaced trace's maximum).
        for i in 0..w {
            if w < 2 || rng.r#gen::<f32>() >= a.swap {
                continue;
            }
            let mine: Vec<usize> = (0..K).filter(|&c| self.present(i, c)).collect();
            if mine.len() < 3 {
                continue;
            }
            let j = (i + 1 + rng.gen_range(0..w - 1)) % w;
            let theirs: Vec<usize> = (0..K).filter(|&c| self.present(j, c)).collect();
            if theirs.is_empty() {
                continue;
            }
            let count = rng.gen_range(1..=3.min(mine.len() - 2));
            let maxlog = self.scal[i * SCAL + 10] * 20.0;
            for &c in mine.choose_multiple(rng, count) {
                let d = *theirs.choose(rng).unwrap();
                let mx = |k: usize, c: usize, me: &Self| (0..T).map(|t| me.tok[at(k, c, 0, t)]).fold(0.0f32, f32::max);
                let (m_own, m_don) = (mx(i, c, self), mx(j, d, self));
                let scale = if m_don > 0.0 { m_own.max(1e-3) / m_don } else { 0.0 };
                for t in 0..T {
                    let lin = self.tok[at(j, d, 0, t)] * scale;
                    let l = (lin * maxlog.exp_m1()).ln_1p();
                    self.tok[at(i, c, 0, t)] = lin;
                    self.tok[at(i, c, 1, t)] = if lin > 0.0 { (l - maxlog).clamp(-10.0, 0.0) / 10.0 + 1.0 } else { 0.0 };
                    self.tok[at(i, c, 2, t)] = self.tok[at(j, d, 2, t)];
                }
                self.swapped[i * K + c] = 1.0;
            }
        }
        // Masked slots of present fragment traces (valid slots only).
        for i in 0..w {
            for c in 0..K {
                if !self.present(i, c) {
                    continue;
                }
                for t in 0..T {
                    if self.tok[at(i, c, 3, t)] > 0.0 && rng.r#gen::<f32>() < a.mask {
                        let r = (i * K + c) * T + t;
                        self.recon[r] = self.tok[at(i, c, 0, t)];
                        self.recon_mask[r] = 1.0;
                        for ch in 0..3 {
                            self.tok[at(i, c, ch, t)] = 0.0;
                        }
                        self.tok[at(i, c, 5, t)] = 1.0;
                    }
                }
            }
        }
        // Hidden library: no intensities in the metadata and a flat attention bias over present fragments.
        for i in 0..w {
            if rng.r#gen::<f32>() >= a.hide_lib {
                continue;
            }
            self.lib_hidden[i] = 1.0;
            for c in 0..K {
                if self.present(i, c) {
                    self.meta[(i * TOK + c) * TMETA] = 0.0;
                    self.bias[i * (TOK + 1) + 1 + c] = 0.0;
                }
            }
        }
    }
}

/// Context batch: B anchors, each with its KN neighbours. The encoder sees `B * (1 + KN)` windows (anchor first; a
/// missing neighbour repeats the anchor and is masked).
pub struct Ctx {
    pub b: usize,
    pub enc: Enc,
    /// `[B, KN, EDGE]`
    pub edge: Vec<f32>,
    /// `[B, KN]` 1 = neighbour present
    pub nmask: Vec<f32>,
    pub label: Vec<f32>,
    pub decoy: Vec<f32>,
}

impl Ctx {
    pub fn build(stems: &[Stem], anchors: &[(usize, usize)], rng: &mut impl Rng) -> Self {
        let b = anchors.len();
        let mut rows = Vec::with_capacity(b * (1 + KN));
        let mut edge = vec![0.0; b * KN * EDGE];
        let mut nmask = vec![0.0; b * KN];
        let mut label = vec![0.0; b];
        let mut decoy = vec![0.0; b];
        for (i, &(s, r)) in anchors.iter().enumerate() {
            let st = &stems[s];
            rows.push((s, r));
            for (k, &j) in st.neighbours(r).iter().enumerate() {
                if j >= 0 {
                    rows.push((s, j as usize));
                    nmask[i * KN + k] = 1.0;
                    for e in 0..EDGE {
                        edge[(i * KN + k) * EDGE + e] = st.edge(r, k, e);
                    }
                } else {
                    rows.push((s, r));
                }
            }
            label[i] = f32::from(st.label[r].max(0));
            decoy[i] = st.wid[r][2] as f32;
        }
        Self { b, enc: Enc::build(stems, &rows, None, rng), edge, nmask, label, decoy }
    }
}

/// Stems listed in a text file (one stem path per line; `#` comments).
pub fn open_list(list: &Path) -> Result<Vec<Stem>> {
    let text = std::fs::read_to_string(list).with_context(|| format!("read {}", list.display()))?;
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| Stem::open(l).with_context(|| format!("stem {l}")))
        .collect()
}
