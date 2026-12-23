use super::learner::{Learner, Scorer};

/// A compact Fisher LDA learner. Semi-supervised callers provide the current target/decoy
/// assignments, then refit this discriminant during each CV iteration.
#[derive(Debug, Clone, Copy)]
pub struct Lda {
    pub regularization: f64,
}

impl Default for Lda { fn default() -> Self { Self { regularization: 1e-9 } } }

#[derive(Debug, Clone)]
struct LdaModel { weights: Vec<f64>, bias: f64 }

impl Scorer for LdaModel {
    fn score(&self, row: &[f64]) -> f64 {
        self.bias + self.weights.iter().zip(row).map(|(w, x)| w * x).sum::<f64>()
    }
    fn weights(&self) -> Option<&[f64]> { Some(&self.weights) }
}

impl Learner for Lda {
    fn fit(&self, rows: &[Vec<f64>], labels: &[bool]) -> Result<Box<dyn Scorer>, String> {
        if rows.is_empty() || rows.len() != labels.len() { return Err("rows and labels differ".into()); }
        let nf = rows[0].len();
        if nf == 0 || rows.iter().any(|r| r.len() != nf) { return Err("invalid feature matrix".into()); }
        let (mut pos, mut neg) = (Vec::new(), Vec::new());
        for (r, &y) in rows.iter().zip(labels) { if y { pos.push(r); } else { neg.push(r); } }
        if pos.is_empty() || neg.is_empty() { return Err("LDA needs both classes".into()); }
        let mean = |class: &[&Vec<f64>]| -> Vec<f64> { (0..nf).map(|j| class.iter().map(|r| r[j]).sum::<f64>() / class.len() as f64).collect() };
        let mp = mean(&pos); let mn = mean(&neg);
        let mut var = vec![self.regularization; nf];
        for (r, &is_pos) in rows.iter().zip(labels) {
            let center = if is_pos { &mp } else { &mn };
            for j in 0..nf { let d = r[j] - center[j]; var[j] += d * d; }
        }
        let denom = (rows.len().saturating_sub(2).max(1)) as f64;
        let weights: Vec<f64> = (0..nf).map(|j| (mp[j] - mn[j]) / (var[j] / denom)).collect();
        let bias = -0.5 * weights.iter().enumerate().map(|(j,w)| w * (mp[j] + mn[j])).sum::<f64>();
        Ok(Box::new(LdaModel { weights, bias }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn separates_two_classes() {
        let rows = vec![vec![3.0, 2.0], vec![2.0, 3.0], vec![-2.0, -3.0], vec![-3.0, -2.0]];
        let model = Lda::default().fit(&rows, &[true, true, false, false]).unwrap();
        assert!(model.score(&rows[0]) > model.score(&rows[2]));
    }
}
