//! Host batches of the v6 model, built from dump v3 stems (see `crate::v5::data::Stem`).

use anyhow::{Context, Result};
use rand::seq::SliceRandom;
use rand::Rng;
use std::path::Path;

use super::{CH, IMB, ISO, K, LIBF, RTF, T, TIM, TM, TOK, TSC, WF};
use crate::v5::data::{h, Stem};

const FRAG: usize = 2 * K * T;
const MS1: usize = 2 * ISO * T;
const IMV: usize = TOK * IMB;
const RT: usize = 2 * T;

/// A dumped run pass with the label set and hard-negative score used for training.
pub struct Run {
    pub s: Stem,
    /// 1 positive, 0 negative, -1 unlabelled.
    pub label: Vec<i8>,
    /// Score that ranks decoy precursors for the hard pool (empty: no hard pool).
    pub hard: Vec<f32>,
}

fn read_f32(p: &Path) -> Result<Vec<f32>> {
    Ok(std::fs::read(p)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Stems of a list file. `aux`: a directory with optional per-stem files `<stem name>.label.i8` (label set replacing the
/// dump labels) and `<stem name>.hard.f32` (hard-pool score; missing: no hard pool).
pub fn open_list(list: &Path, aux: Option<&Path>) -> Result<Vec<Run>> {
    let text = std::fs::read_to_string(list).with_context(|| format!("read {}", list.display()))?;
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let s = Stem::open(l).with_context(|| format!("stem {l}"))?;
            let name = s.path.file_name().unwrap().to_string_lossy().to_string();
            let file = |ext: &str| aux.map(|d| d.join(format!("{name}.{ext}"))).filter(|p| p.exists());
            let label = match file("label.i8") {
                Some(p) => std::fs::read(&p)?.into_iter().map(|b| b as i8).collect(),
                None => s.label.clone(),
            };
            let hard = match file("hard.f32") {
                Some(p) => read_f32(&p)?,
                None => Vec::new(),
            };
            anyhow::ensure!(label.len() == s.n && (hard.is_empty() || hard.len() == s.n), "{l}: label/hard length");
            Ok(Run { s, label, hard })
        })
        .collect()
}

/// Model inputs of W windows (row-major host buffers).
#[derive(Default)]
pub struct Enc {
    pub w: usize,
    /// `[W, TOK, CH, T]`
    pub tok: Vec<f32>,
    /// `[W, TOK, TM]`
    pub flags: Vec<f32>,
    /// `[W, TOK, TIM]`
    pub im: Vec<f32>,
    /// `[W, TOK, TSC]`
    pub tsc: Vec<f32>,
    /// `[W, TOK, TOK]` co-elution (Pearson, best of lags -1..1; 0 without signal).
    pub coel: Vec<f32>,
    /// `[W, TOK]` 1 present token.
    pub present: Vec<f32>,
    /// `[W, K, LIBF]` library features (library head only).
    pub lib: Vec<f32>,
    /// `[W, RTF]`
    pub rtf: Vec<f32>,
    /// `[W, WF]`
    pub wf: Vec<f32>,
    /// Self-supervised targets: `[W, K, T]` linear share and its mask, `[W, K]` swapped flags.
    pub recon: Vec<f32>,
    pub recon_mask: Vec<f32>,
    pub swapped: Vec<f32>,
    /// `[W]` fragment window maximum above the noise level (log), to rebuild channel 2 of swapped traces.
    flvl: Vec<f32>,
}

#[inline]
fn at(i: usize, tok: usize, ch: usize, t: usize) -> usize {
    ((i * TOK + tok) * CH + ch) * T + t
}

impl Enc {
    pub fn new(w: usize) -> Self {
        Self {
            w,
            tok: vec![0.0; w * TOK * CH * T],
            flags: vec![0.0; w * TOK * TM],
            im: vec![0.0; w * TOK * TIM],
            tsc: vec![0.0; w * TOK * TSC],
            coel: vec![0.0; w * TOK * TOK],
            present: vec![0.0; w * TOK],
            lib: vec![0.0; w * K * LIBF],
            rtf: vec![0.0; w * RTF],
            wf: vec![0.0; w * WF],
            recon: vec![0.0; w * K * T],
            recon_mask: vec![0.0; w * K * T],
            swapped: vec![0.0; w * K],
            flvl: vec![0.0; w],
        }
    }

    /// Window `row` of `s` into slot `i`. `lib_row`: the row whose library intensities are used (`row` itself except for
    /// mismatched-library negatives).
    pub fn set(&mut self, i: usize, s: &Stem, row: usize, lib_row: usize) {
        let fb = row * FRAG;
        let mb = row * MS1;
        let rb = row * RT;
        let present_f = |c: usize| s.wmeta(row, 22 + c) > 0.0;
        let has_ms1 = s.wmeta(row, 2) > 0.0;
        // Per group (fragments, MS1): maximum and noise level (median of the nonzero log intensities).
        for (base, n, off, ppm_off, rt_off, tok0, present) in [
            (&s.frag, K, fb, fb + K * T, rb, 0usize, (0..K).map(present_f).collect::<Vec<_>>()),
            (&s.ms1, ISO, mb, mb + ISO * T, rb + T, K, vec![has_ms1; ISO]),
        ] {
            let mut logs = Vec::with_capacity(n * T);
            let mut maxlog = 0.0f32;
            for c in 0..n {
                if !present[c] {
                    continue;
                }
                for t in 0..T {
                    let l = h(base, off + c * T + t);
                    if l > 0.0 {
                        logs.push(l);
                        maxlog = maxlog.max(l);
                    }
                }
            }
            let noise = if logs.is_empty() {
                0.0
            } else {
                let m = logs.len() / 2;
                *logs.select_nth_unstable_by(m, |a, b| a.total_cmp(b)).1
            };
            let denom = maxlog.exp_m1().max(1e-6);
            if tok0 == 0 {
                self.flvl[i] = maxlog - noise;
            }
            for c in 0..n {
                let tok = tok0 + c;
                if !present[c] {
                    continue;
                }
                self.present[i * TOK + tok] = 1.0;
                let (mut nsig, mut tmax) = (0usize, 0.0f32);
                for t in 0..T {
                    let l = h(base, off + c * T + t);
                    let rt = h(&s.rt, rt_off + t);
                    if l > 0.0 {
                        self.tok[at(i, tok, 0, t)] = (l - maxlog).clamp(-10.0, 0.0) / 10.0 + 1.0;
                        self.tok[at(i, tok, 1, t)] = l.exp_m1() / denom;
                        self.tok[at(i, tok, 2, t)] = ((l - noise) / 5.0).clamp(-2.0, 2.0);
                        self.tok[at(i, tok, 3, t)] = h(base, ppm_off + c * T + t);
                        nsig += 1;
                        tmax = tmax.max(l);
                    }
                    self.tok[at(i, tok, 4, t)] = if rt.is_finite() { 1.0 } else { 0.0 };
                }
                let sc = (i * TOK + tok) * TSC;
                self.tsc[sc] = nsig as f32 / T as f32;
                self.tsc[sc + 1] = if nsig > 0 { ((tmax - noise) / 5.0).clamp(-2.0, 2.0) } else { -2.0 };
            }
        }
        for tok in 0..TOK {
            let o = (i * TOK + tok) * TM;
            if tok < K {
                self.flags[o] = 1.0;
            } else {
                self.flags[o + 1 + tok - K] = 1.0;
            }
            self.flags[o + 4] = self.present[i * TOK + tok];
            // Mobility profile: shape and log total.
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
        // Library features (library head): shares and ranks of the present fragments of `lib_row`, in this window's
        // fragment order.
        let lib: Vec<f32> = (0..K).map(|c| if present_f(c) { s.wmeta(lib_row, 10 + c).max(0.0) } else { 0.0 }).collect();
        let total: f32 = lib.iter().sum();
        for c in 0..K {
            if !present_f(c) {
                continue;
            }
            let o = (i * K + c) * LIBF;
            let rank = lib.iter().enumerate().filter(|&(j, &v)| present_f(j) && (v > lib[c] || (v == lib[c] && j < c))).count();
            self.lib[o] = if total > 0.0 { lib[c] / total } else { 0.0 };
            self.lib[o + 1] = rank as f32 / K as f32;
            self.lib[o + 2] = 1.0;
        }
        self.rtf[i * RTF] = s.wmeta(row, 0);
        self.rtf[i * RTF + 1] = s.wmeta(row, 1);
    }

    /// Co-elution matrix of every window from the linear-share channel (after any augmentation).
    pub fn finish(&mut self) {
        let mut z = vec![0.0f32; TOK * T];
        let mut ok = [false; TOK];
        for i in 0..self.w {
            for tok in 0..TOK {
                let x = &self.tok[at(i, tok, 1, 0)..at(i, tok, 1, 0) + T];
                let mean = x.iter().sum::<f32>() / T as f32;
                let var: f32 = x.iter().map(|v| (v - mean) * (v - mean)).sum();
                ok[tok] = self.present[i * TOK + tok] > 0.0 && var > 1e-12;
                let sd = var.sqrt().max(1e-6);
                for t in 0..T {
                    z[tok * T + t] = (x[t] - mean) / sd;
                }
            }
            for a in 0..TOK {
                for b in 0..TOK {
                    let o = (i * TOK + a) * TOK + b;
                    if a == b || !ok[a] || !ok[b] {
                        self.coel[o] = 0.0;
                        continue;
                    }
                    let mut best = f32::MIN;
                    for lag in [-1i32, 0, 1] {
                        let mut s = 0.0;
                        for t in 0..T as i32 {
                            let u = t + lag;
                            if (0..T as i32).contains(&u) {
                                s += z[a * T + t as usize] * z[b * T + u as usize];
                            }
                        }
                        best = best.max(s);
                    }
                    self.coel[o] = best;
                }
            }
        }
        self.window_features();
    }

    /// Library head window features (see `WF`) from the linear-share channel, the co-elution matrix and the library
    /// shares in use.
    pub fn window_features(&mut self) {
        for i in 0..self.w {
            let present: Vec<usize> = (0..K).filter(|&c| self.present[i * TOK + c] > 0.0).collect();
            let lin = |c: usize, t: usize| self.tok[at(i, c, 1, t)];
            let apex: Vec<usize> = present.iter().copied().filter(|&c| (T / 2 - 1..=T / 2 + 1).any(|t| lin(c, t) > 0.0)).collect();
            let area: Vec<f32> = present.iter().map(|&c| (T / 2 - 2..=T / 2 + 2).map(|t| lin(c, t)).sum()).collect();
            let sum: f32 = area.iter().sum();
            let top = area.iter().copied().fold(0.0f32, f32::max);
            let (mut co, mut nco) = (0.0f32, 0usize);
            for &a in &apex {
                for &b in &apex {
                    if a != b {
                        co += self.coel[(i * TOK + a) * TOK + b];
                        nco += 1;
                    }
                }
            }
            let libv: Vec<f32> = present.iter().map(|&c| self.lib[(i * K + c) * LIBF]).collect();
            let dot: f32 = area.iter().zip(&libv).map(|(a, l)| a * l).sum();
            let na: f32 = area.iter().map(|a| a * a).sum::<f32>().sqrt();
            let nl: f32 = libv.iter().map(|l| l * l).sum::<f32>().sqrt();
            let o = i * WF;
            self.wf[o] = apex.len() as f32 / present.len().max(1) as f32;
            self.wf[o + 1] = if sum > 0.0 { top / sum } else { 0.0 };
            self.wf[o + 2] = if nco > 0 { co / nco as f32 } else { 0.0 };
            self.wf[o + 3] = if na > 0.0 && nl > 0.0 { dot / (na * nl) } else { 0.0 };
        }
    }

    /// Self-supervised augmentation: in a third of the windows, 1-3 fragment traces with apex signal are replaced by
    /// traces of another window that have a real peak (signal in >= 3 of the 5 central slots; shape only, scaled to the
    /// replaced trace's maximum), keeping at least one original apex fragment; and 15 % of the valid slots of present
    /// fragment traces masked (reconstruction targets).
    pub fn augment(&mut self, rng: &mut impl Rng) {
        let w = self.w;
        let lin = |me: &Self, k: usize, c: usize, t: usize| me.tok[at(k, c, 1, t)];
        for i in 0..w {
            if w < 2 || rng.r#gen::<f32>() >= 0.33 {
                continue;
            }
            let mine: Vec<usize> = (0..K)
                .filter(|&c| self.present[i * TOK + c] > 0.0 && (T / 2 - 1..=T / 2 + 1).any(|t| lin(self, i, c, t) > 0.0))
                .collect();
            if mine.len() < 2 {
                continue;
            }
            let j = (i + 1 + rng.gen_range(0..w - 1)) % w;
            let theirs: Vec<usize> = (0..K)
                .filter(|&c| {
                    self.present[j * TOK + c] > 0.0 && (T / 2 - 2..=T / 2 + 2).filter(|&t| lin(self, j, c, t) > 0.0).count() >= 3
                })
                .collect();
            if theirs.is_empty() {
                continue;
            }
            let count = rng.gen_range(1..=3.min(mine.len() - 1));
            for &c in mine.choose_multiple(rng, count) {
                let d = *theirs.choose(rng).unwrap();
                let mx = |k: usize, c: usize, me: &Self| (0..T).map(|t| me.tok[at(k, c, 1, t)]).fold(0.0f32, f32::max);
                let (m_own, m_don) = (mx(i, c, self), mx(j, d, self));
                let scale = if m_don > 0.0 { m_own.max(1e-3) / m_don } else { 0.0 };
                for t in 0..T {
                    let lin = (self.tok[at(j, d, 1, t)] * scale).min(1.0);
                    self.tok[at(i, c, 1, t)] = lin;
                    self.tok[at(i, c, 0, t)] = if lin > 0.0 { (lin.ln() / 10.0 + 1.0).max(0.0) } else { 0.0 };
                    self.tok[at(i, c, 2, t)] =
                        if lin > 0.0 { ((self.flvl[i] + lin.ln().max(-10.0)) / 5.0).clamp(-2.0, 2.0) } else { 0.0 };
                    self.tok[at(i, c, 3, t)] = self.tok[at(j, d, 3, t)];
                }
                // The swapped-in trace keeps its own signal share and mobility profile (no mismatch cue).
                self.tsc[(i * TOK + c) * TSC] = self.tsc[(j * TOK + d) * TSC];
                let (oi, oj) = ((i * TOK + c) * TIM, (j * TOK + d) * TIM);
                for q in 0..TIM {
                    self.im[oi + q] = self.im[oj + q];
                }
                self.swapped[i * K + c] = 1.0;
            }
        }
        for i in 0..w {
            for c in 0..K {
                if self.present[i * TOK + c] == 0.0 {
                    continue;
                }
                for t in 0..T {
                    if self.tok[at(i, c, 4, t)] > 0.0 && rng.r#gen::<f32>() < 0.15 {
                        let r = (i * K + c) * T + t;
                        self.recon[r] = self.tok[at(i, c, 1, t)];
                        self.recon_mask[r] = 1.0;
                        for ch in 0..4 {
                            self.tok[at(i, c, ch, t)] = 0.0;
                        }
                        self.tok[at(i, c, 5, t)] = 1.0;
                    }
                }
            }
        }
    }

    /// Gate X: library intensity shares of present fragments multiplied by log-normal noise (`sd`), renormalised and
    /// re-ranked. Returns (pairs with kept order, pairs compared).
    pub fn perturb_lib(&mut self, sd: f32, rng: &mut impl Rng) -> (usize, usize) {
        let (mut kept, mut total) = (0, 0);
        for i in 0..self.w {
            let o = |c: usize| (i * K + c) * LIBF;
            let present: Vec<usize> = (0..K).filter(|&c| self.lib[o(c) + 2] > 0.0).collect();
            let old: Vec<f32> = present.iter().map(|&c| self.lib[o(c)]).collect();
            let new: Vec<f32> = old
                .iter()
                .map(|&v| {
                    let z: f32 = (0..12).map(|_| rng.r#gen::<f32>()).sum::<f32>() - 6.0;
                    v * (sd * z).exp()
                })
                .collect();
            let sum: f32 = new.iter().sum();
            for (a, &c) in present.iter().enumerate() {
                self.lib[o(c)] = if sum > 0.0 { new[a] / sum } else { 0.0 };
                let rank = (0..present.len()).filter(|&b| new[b] > new[a] || (new[b] == new[a] && b < a)).count();
                self.lib[o(c) + 1] = rank as f32 / K as f32;
                for b in a + 1..present.len() {
                    if old[a] != old[b] {
                        total += 1;
                        kept += usize::from((old[a] > old[b]) == (new[a] > new[b]));
                    }
                }
            }
        }
        self.window_features();
        (kept, total)
    }

    /// Inputs of `rows` (run index, row, library row).
    pub fn build(runs: &[Run], rows: &[(usize, usize, usize)], ssl: bool, rng: &mut impl Rng) -> Self {
        let mut e = Self::new(rows.len());
        for (i, &(r, row, lib_row)) in rows.iter().enumerate() {
            e.set(i, &runs[r].s, row, lib_row);
        }
        if ssl {
            e.augment(rng);
        }
        e.finish();
        e
    }
}

/// Windows with real signal: at least 3 present fragments with signal within one slot of the apex.
pub fn signal_rows(s: &Stem) -> Vec<u32> {
    (0..s.n)
        .filter(|&r| {
            let fb = r * FRAG;
            (0..K)
                .filter(|&c| s.wmeta(r, 22 + c) > 0.0 && (T / 2 - 1..=T / 2 + 1).any(|t| h(&s.frag, fb + c * T + t) > 0.0))
                .count()
                >= 3
        })
        .map(|r| r as u32)
        .collect()
}
