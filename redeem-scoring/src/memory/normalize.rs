use crate::io::pin::Pin;

pub use crate::memory::norm::{per_row_sorted, score, Norm};

pub fn stdv(pin: &Pin) -> Norm {
    norm_of(pin.rows.len(), pin.rows.nfeat(), |f| {
        pin.rows.for_each_block(|_, block| f(block));
    })
}

/// The mean and inverse standard deviation of each of `nf` features over `n` rows that
/// `blocks` hands, block by block (rows of `nf` features laid out back to back), to the
/// function it is given; called twice. A constant feature takes its value as the mean; a
/// feature without spread, or no row, gets an inverse deviation of 1.
pub(crate) fn norm_of(n: usize, nf: usize, blocks: impl Fn(&mut dyn FnMut(&[f32]))) -> Norm {
    let n = n as f64;
    let mut mean = vec![0.0f64; nf];
    let mut lo = vec![f32::INFINITY; nf];
    let mut hi = vec![f32::NEG_INFINITY; nf];
    blocks(&mut |block| {
        for row in block.chunks_exact(nf) {
            for (((m, l), h), &x) in mean.iter_mut().zip(&mut lo).zip(&mut hi).zip(row) {
                *m += f64::from(x);
                *l = l.min(x);
                *h = h.max(x);
            }
        }
    });
    if n > 0.0 {
        for m in mean.iter_mut() {
            *m /= n;
        }
    }
    for ((m, &l), &h) in mean.iter_mut().zip(&lo).zip(&hi) {
        if l == h {
            *m = f64::from(l);
        }
    }
    let mut ss = vec![0.0f64; nf];
    blocks(&mut |block| {
        for row in block.chunks_exact(nf) {
            for ((s, &m), &x) in ss.iter_mut().zip(&mean).zip(row) {
                let d = f64::from(x) - m;
                *s += d * d;
            }
        }
    });
    let inv_sd = ss
        .iter()
        .map(|&s| {
            if s <= 0.0 || n == 0.0 {
                1.0
            } else {
                1.0 / (s / n).sqrt()
            }
        })
        .collect();
    Norm { mean, inv_sd }
}

pub fn raw_weights(norm: &Norm, w: &[f64]) -> Vec<f64> {
    let nf = norm.mean.len();
    let mut out = Vec::with_capacity(nf + 1);
    let mut sum = 0.0;
    for ((&wi, &sd), &m) in w.iter().zip(&norm.inv_sd).zip(&norm.mean) {
        let r = wi * sd;
        sum += m * r;
        out.push(r);
    }
    out.push(w[nf] - sum);
    out
}
