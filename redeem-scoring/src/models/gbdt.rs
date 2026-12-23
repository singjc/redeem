use crate::learn::learner::{FitError, Learner, RowsView, TrainView};
use crate::learn::train::Sample;
use rayon::prelude::*;

#[derive(Debug, Clone)]
pub struct Gbdt {
    pub trees: usize,
    pub learning_rate: f64,
    pub max_leaves: usize,
    pub max_depth: usize,
    pub min_leaf: usize,
    pub l2: f64,
    pub max_bins: usize,
}

impl Default for Gbdt {
    fn default() -> Self {
        Self {
            trees: 100,
            learning_rate: 0.1,
            max_leaves: 31,
            max_depth: 8,
            min_leaf: 20,
            l2: 1.0,
            max_bins: 255,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GbdtModel {
    pub base: f64,
    pub trees: Vec<Tree>,
}

#[derive(Debug, Clone)]
pub struct Tree {
    nodes: Vec<Node>,
}

#[derive(Debug, Clone)]
struct Node {
    feature: u32,
    threshold: f32,
    left: u32,
    right: u32,
    value: f32,
}

#[derive(Clone, Copy, Default)]
struct BinStat {
    g: f64,
    h: f64,
    n: usize,
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

impl Gbdt {
    fn bins(&self, columns: &[Vec<f32>], n: usize, nf: usize) -> (Vec<Vec<f32>>, Vec<u8>) {
        let nb = self.max_bins.clamp(2, 255);
        let edges: Vec<Vec<f32>> = columns
            .par_iter()
            .map(|column| {
                let mut values = column.clone();
                values.sort_by(|a, b| a.total_cmp(b));
                values.dedup_by(|a, b| a == b);
                if values.len() <= 1 {
                    return Vec::new();
                }
                let count = nb.min(values.len());
                (1..count)
                    .map(|i| values[(i * values.len() / count).min(values.len() - 1)])
                    .collect()
            })
            .collect();
        let mut binned = vec![0u8; n * nf];
        for f in 0..nf {
            for i in 0..n {
                binned[f * n + i] = edges[f].partition_point(|&x| x < columns[f][i]) as u8;
            }
        }
        (edges, binned)
    }

    #[allow(clippy::too_many_arguments)]
    fn grow_tree(
        &self,
        edges: &[Vec<f32>],
        bins: &[u8],
        n: usize,
        rows: &[usize],
        grad: &[f64],
        hess: &[f64],
        nf: usize,
        nbin: usize,
    ) -> Tree {
        let mut tree = Tree { nodes: Vec::new() };
        let mut leaves = 1;
        self.grow_node(
            &mut tree,
            edges,
            bins,
            n,
            rows,
            grad,
            hess,
            nf,
            nbin,
            0,
            &mut leaves,
        );
        tree
    }

    #[allow(clippy::too_many_arguments)]
    fn grow_node(
        &self,
        tree: &mut Tree,
        edges: &[Vec<f32>],
        bins: &[u8],
        n: usize,
        rows: &[usize],
        grad: &[f64],
        hess: &[f64],
        nf: usize,
        nbin: usize,
        depth: usize,
        leaves: &mut usize,
    ) -> u32 {
        let sum_g: f64 = rows.iter().map(|&i| grad[i]).sum();
        let sum_h: f64 = rows.iter().map(|&i| hess[i]).sum();
        let value = (-sum_g / (sum_h + self.l2) * self.learning_rate) as f32;
        let index = tree.nodes.len() as u32;
        tree.nodes.push(Node {
            feature: u32::MAX,
            threshold: 0.0,
            left: 0,
            right: 0,
            value,
        });
        if depth >= self.max_depth || rows.len() < self.min_leaf * 2 || *leaves >= self.max_leaves {
            return index;
        }
        let hist: Vec<Vec<BinStat>> = (0..nf)
            .into_par_iter()
            .map(|f| {
                let mut h = vec![BinStat::default(); nbin];
                for &i in rows {
                    let b = bins[f * n + i] as usize;
                    h[b].g += grad[i];
                    h[b].h += hess[i];
                    h[b].n += 1;
                }
                h
            })
            .collect();
        let parent = sum_g * sum_g / (sum_h + self.l2);
        let best = (0..nf)
            .into_par_iter()
            .filter_map(|f| {
                let mut gl = 0.0;
                let mut hl = 0.0;
                let mut nl = 0usize;
                let mut best = None;
                for (b, stat) in hist[f].iter().enumerate().take(nbin.saturating_sub(1)) {
                    gl += stat.g;
                    hl += stat.h;
                    nl += stat.n;
                    let nr = rows.len() - nl;
                    if nl < self.min_leaf || nr < self.min_leaf {
                        continue;
                    }
                    let gr = sum_g - gl;
                    let hr = sum_h - hl;
                    let gain = gl * gl / (hl + self.l2) + gr * gr / (hr + self.l2) - parent;
                    if gain > 0.0 && best.is_none_or(|(_, _, g): (usize, usize, f64)| gain > g) {
                        best = Some((b, nl, gain));
                    }
                }
                best.map(|(b, _, gain)| (f, b, gain))
            })
            .reduce_with(|a, b| {
                if a.2 > b.2 || (a.2 == b.2 && a.0 < b.0) {
                    a
                } else {
                    b
                }
            });
        let Some((feature, split, _)) = best else {
            return index;
        };
        let threshold = edges[feature][split];
        let mut left = Vec::with_capacity(rows.len());
        let mut right = Vec::with_capacity(rows.len());
        for &i in rows {
            if bins[feature * n + i] as usize <= split {
                left.push(i);
            } else {
                right.push(i);
            }
        }
        if left.len() < self.min_leaf || right.len() < self.min_leaf {
            return index;
        }
        *leaves += 1;
        let li = self.grow_node(
            tree,
            edges,
            bins,
            n,
            &left,
            grad,
            hess,
            nf,
            nbin,
            depth + 1,
            leaves,
        );
        let ri = self.grow_node(
            tree,
            edges,
            bins,
            n,
            &right,
            grad,
            hess,
            nf,
            nbin,
            depth + 1,
            leaves,
        );
        tree.nodes[index as usize] = Node {
            feature: feature as u32,
            threshold,
            left: li,
            right: ri,
            value: 0.0,
        };
        index
    }

    fn tree_score(tree: &Tree, row: &[f32]) -> f32 {
        let mut i = 0usize;
        loop {
            let node = &tree.nodes[i];
            if node.feature == u32::MAX {
                return node.value;
            }
            i = if row[node.feature as usize] <= node.threshold {
                node.left as usize
            } else {
                node.right as usize
            };
        }
    }
}

impl Learner for Gbdt {
    type Model = GbdtModel;
    fn name(&self) -> &'static str {
        "gbdt"
    }
    fn fit<S: Sample>(
        &self,
        view: &TrainView<'_, S>,
        _warm: Option<&Self::Model>,
        _seed: u64,
    ) -> Result<Self::Model, FitError> {
        let (n, pos) = view.counts();
        if pos == 0 || pos == n {
            return Err(FitError::SingleClass { pos, n });
        }
        let nf = view.nf();
        let mut rows = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        view.for_each(|row, target, _| {
            rows.push(row.to_vec());
            y.push(usize::from(target));
        });
        let base = (pos as f64 / (n - pos) as f64).ln();
        let columns: Vec<Vec<f32>> = (0..nf)
            .map(|f| rows.iter().map(|r| r[f]).collect())
            .collect();
        let (edges, binned) = self.bins(&columns, n, nf);
        let nbin = edges.iter().map(|e| e.len() + 1).max().unwrap_or(1).max(1);
        let mut raw = vec![base; n];
        let mut trees = Vec::with_capacity(self.trees);
        for _ in 0..self.trees {
            let mut grad = vec![0.0; n];
            let mut hess = vec![0.0; n];
            for i in 0..n {
                let p = sigmoid(raw[i]);
                grad[i] = p - y[i] as f64;
                hess[i] = (p * (1.0 - p)).max(1e-6);
            }
            let indices: Vec<usize> = (0..n).collect();
            let tree = self.grow_tree(&edges, &binned, n, &indices, &grad, &hess, nf, nbin);
            for i in 0..n {
                raw[i] += f64::from(Self::tree_score(&tree, &rows[i]));
            }
            trees.push(tree);
        }
        Ok(GbdtModel { base, trees })
    }
    fn score(&self, model: &Self::Model, rows: &RowsView<'_>, out: &mut [f32]) {
        for i in 0..rows.len().min(out.len()) {
            let row = rows.row(i);
            out[i] = (model.base
                + model
                    .trees
                    .iter()
                    .map(|t| f64::from(Self::tree_score(t, row)))
                    .sum::<f64>()) as f32;
        }
    }
    fn data_bytes(&self, rows: usize, nf: usize) -> u64 {
        (rows * nf + rows * 16) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn model_scores() {
        let tree = Tree {
            nodes: vec![
                Node {
                    feature: 0,
                    threshold: 0.0,
                    left: 1,
                    right: 2,
                    value: 0.0,
                },
                Node {
                    feature: u32::MAX,
                    threshold: 0.0,
                    left: 0,
                    right: 0,
                    value: -1.0,
                },
                Node {
                    feature: u32::MAX,
                    threshold: 0.0,
                    left: 0,
                    right: 0,
                    value: 1.0,
                },
            ],
        };
        assert_eq!(Gbdt::tree_score(&tree, &[-1.0]), -1.0);
        assert_eq!(Gbdt::tree_score(&tree, &[1.0]), 1.0);
    }
}
