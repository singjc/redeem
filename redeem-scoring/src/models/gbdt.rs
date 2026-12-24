use crate::learn::learner::{FitError, Learner, RowsView, TrainView};
use crate::learn::train::Sample;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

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
#[derive(Clone, Copy)]
struct Split {
    feature: usize,
    bin: usize,
    gain: f64,
}
#[derive(Clone, Copy)]
struct OpenLeaf {
    id: usize,
    gain: f64,
}
impl PartialEq for OpenLeaf {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.gain == other.gain
    }
}
impl Eq for OpenLeaf {}
impl Ord for OpenLeaf {
    fn cmp(&self, other: &Self) -> Ordering {
        self.gain
            .total_cmp(&other.gain)
            .then_with(|| other.id.cmp(&self.id))
    }
}
impl PartialOrd for OpenLeaf {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}
fn gain(g: f64, h: f64, l2: f64) -> f64 {
    g * g / (h + l2)
}

impl Gbdt {
    fn make_bins(&self, columns: &[Vec<f32>], n: usize) -> (Vec<Vec<f32>>, Vec<u8>) {
        let count = self.max_bins.clamp(2, 255);
        let edges: Vec<Vec<f32>> = columns
            .par_iter()
            .map(|column| {
                let mut values = column.clone();
                values.sort_by(|a, b| a.total_cmp(b));
                let mut out = Vec::new();
                for i in 1..count {
                    let edge = values[(i * n / count).min(n.saturating_sub(1))];
                    if out.last().is_none_or(|&x| x != edge) {
                        out.push(edge);
                    }
                }
                out
            })
            .collect();
        let mut bins = vec![0u8; columns.len() * n];
        for (f, column) in columns.iter().enumerate() {
            for (i, &x) in column.iter().enumerate() {
                bins[f * n + i] = edges[f].partition_point(|&e| e < x) as u8;
            }
        }
        (edges, bins)
    }

    fn histogram(
        &self,
        rows: &[usize],
        bins: &[u8],
        n: usize,
        grad: &[f64],
        hess: &[f64],
        nf: usize,
        nbin: usize,
    ) -> Vec<BinStat> {
        (0..nf)
            .into_par_iter()
            .map(|f| {
                let mut out = vec![BinStat::default(); nbin];
                for &row in rows {
                    let b = bins[f * n + row] as usize;
                    out[b].g += grad[row];
                    out[b].h += hess[row];
                    out[b].n += 1;
                }
                out
            })
            .flatten()
            .collect()
    }

    fn best_split(&self, hist: &[BinStat], rows: usize, nf: usize, nbin: usize) -> Option<Split> {
        let min_leaf = self.min_leaf.max(1);
        let mut best = None;
        for f in 0..nf {
            let h = &hist[f * nbin..(f + 1) * nbin];
            let (mut gl, mut hl, mut nl) = (0.0, 0.0, 0);
            let parent = gain(
                h.iter().map(|x| x.g).sum(),
                h.iter().map(|x| x.h).sum(),
                self.l2,
            );
            for b in 0..nbin.saturating_sub(1) {
                gl += h[b].g;
                hl += h[b].h;
                nl += h[b].n;
                let nr = rows.saturating_sub(nl);
                if nl < min_leaf || nr < min_leaf {
                    continue;
                }
                let gr = h.iter().map(|x| x.g).sum::<f64>() - gl;
                let hr = h.iter().map(|x| x.h).sum::<f64>() - hl;
                let score = gain(gl, hl, self.l2) + gain(gr, hr, self.l2) - parent;
                if score > 0.0
                    && best.is_none_or(|x: Split| {
                        score > x.gain || (score == x.gain && (f, b) < (x.feature, x.bin))
                    })
                {
                    best = Some(Split {
                        feature: f,
                        bin: b,
                        gain: score,
                    });
                }
            }
        }
        best
    }

    #[allow(clippy::too_many_arguments)]
    fn grow_tree(
        &self,
        edges: &[Vec<f32>],
        bins: &[u8],
        n: usize,
        grad: &[f64],
        hess: &[f64],
        nf: usize,
        nbin: usize,
    ) -> Tree {
        struct Leaf {
            rows: Vec<usize>,
            hist: Vec<BinStat>,
            depth: usize,
            node: usize,
            split: Option<Split>,
        }
        let mut tree = Tree { nodes: Vec::new() };
        let all: Vec<usize> = (0..n).collect();
        let root_hist = self.histogram(&all, bins, n, grad, hess, nf, nbin);
        let root_split = self.best_split(&root_hist, n, nf, nbin);
        let root_value = (-grad.iter().sum::<f64>() / (hess.iter().sum::<f64>() + self.l2)
            * self.learning_rate) as f32;
        tree.nodes.push(Node {
            feature: u32::MAX,
            threshold: 0.0,
            left: 0,
            right: 0,
            value: root_value,
        });
        let mut leaves = vec![Leaf {
            rows: all,
            hist: root_hist,
            depth: 0,
            node: 0,
            split: root_split,
        }];
        let mut open = BinaryHeap::new();
        if let Some(s) = root_split {
            open.push(OpenLeaf {
                id: 0,
                gain: s.gain,
            });
        }
        while leaves.len() < self.max_leaves.max(1) {
            let Some(item) = open.pop() else {
                break;
            };
            let (leaf_rows, leaf_hist, leaf_depth, leaf_node, split) = {
                let leaf = &leaves[item.id];
                (
                    leaf.rows.clone(),
                    leaf.hist.clone(),
                    leaf.depth,
                    leaf.node,
                    leaf.split,
                )
            };
            let Some(split) = split else {
                continue;
            };
            if leaf_depth >= self.max_depth {
                continue;
            }
            let mut left_rows = Vec::new();
            let mut right_rows = Vec::new();
            for &row in &leaf_rows {
                if bins[split.feature * n + row] as usize <= split.bin {
                    left_rows.push(row);
                } else {
                    right_rows.push(row);
                }
            }
            if left_rows.len() < self.min_leaf.max(1) || right_rows.len() < self.min_leaf.max(1) {
                continue;
            }
            let (small, small_left) = if left_rows.len() <= right_rows.len() {
                (&left_rows, true)
            } else {
                (&right_rows, false)
            };
            let small_hist = self.histogram(small, bins, n, grad, hess, nf, nbin);
            let mut large_hist = leaf_hist;
            for (dst, src) in large_hist.iter_mut().zip(&small_hist) {
                dst.g -= src.g;
                dst.h -= src.h;
                dst.n -= src.n;
            }
            let (left_hist, right_hist) = if small_left {
                (small_hist, large_hist)
            } else {
                (large_hist, small_hist)
            };
            let left_value = (-left_rows.iter().map(|&r| grad[r]).sum::<f64>()
                / (left_rows.iter().map(|&r| hess[r]).sum::<f64>() + self.l2)
                * self.learning_rate) as f32;
            let right_value = (-right_rows.iter().map(|&r| grad[r]).sum::<f64>()
                / (right_rows.iter().map(|&r| hess[r]).sum::<f64>() + self.l2)
                * self.learning_rate) as f32;
            let left_node = tree.nodes.len();
            tree.nodes.push(Node {
                feature: u32::MAX,
                threshold: 0.0,
                left: 0,
                right: 0,
                value: left_value,
            });
            let right_node = tree.nodes.len();
            tree.nodes.push(Node {
                feature: u32::MAX,
                threshold: 0.0,
                left: 0,
                right: 0,
                value: right_value,
            });
            tree.nodes[leaf_node] = Node {
                feature: split.feature as u32,
                threshold: edges[split.feature][split.bin],
                left: left_node as u32,
                right: right_node as u32,
                value: 0.0,
            };
            let left_id = leaves.len();
            let left_split = self.best_split(&left_hist, left_rows.len(), nf, nbin);
            leaves.push(Leaf {
                rows: left_rows,
                hist: left_hist,
                depth: leaf_depth + 1,
                node: left_node,
                split: left_split,
            });
            if let Some(s) = left_split {
                open.push(OpenLeaf {
                    id: left_id,
                    gain: s.gain,
                });
            }
            let right_id = leaves.len();
            let right_split = self.best_split(&right_hist, right_rows.len(), nf, nbin);
            leaves.push(Leaf {
                rows: right_rows,
                hist: right_hist,
                depth: leaf_depth + 1,
                node: right_node,
                split: right_split,
            });
            if let Some(s) = right_split {
                open.push(OpenLeaf {
                    id: right_id,
                    gain: s.gain,
                });
            }
        }
        tree
    }
    fn tree_score(tree: &Tree, row: &[f32]) -> f32 {
        let mut i = 0;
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
        warm: Option<&Self::Model>,
        _seed: u64,
    ) -> Result<Self::Model, FitError> {
        let (n, pos) = view.counts();
        if pos == 0 || pos == n {
            return Err(FitError::SingleClass { pos, n });
        }
        let nf = view.nf();
        let mut columns = vec![Vec::with_capacity(n); nf];
        let mut y = Vec::with_capacity(n);
        view.for_each(|row, target, _| {
            for (column, &x) in columns.iter_mut().zip(row) {
                column.push(x);
            }
            y.push(usize::from(target));
        });
        let base = (pos as f64 / (n - pos) as f64).ln();
        let (edges, bins) = self.make_bins(&columns, n);
        let nbin = edges.iter().map(|e| e.len() + 1).max().unwrap_or(1);
        let mut raw = vec![base; n];
        let mut grad = vec![0.0; n];
        let mut hess = vec![0.0; n];
        let rounds = if warm.is_some() {
            self.trees.min(20)
        } else {
            self.trees
        };
        let mut trees = Vec::with_capacity(rounds);
        let mut row = vec![0.0f32; nf];
        for _ in 0..rounds {
            for i in 0..n {
                let p = sigmoid(raw[i]);
                grad[i] = p - y[i] as f64;
                hess[i] = (p * (1.0 - p)).max(1e-6);
            }
            let tree = self.grow_tree(&edges, &bins, n, &grad, &hess, nf, nbin);
            for i in 0..n {
                for f in 0..nf {
                    row[f] = columns[f][i];
                }
                raw[i] += f64::from(Self::tree_score(&tree, &row));
            }
            trees.push(tree);
        }
        Ok(GbdtModel { base, trees })
    }
    fn score(&self, model: &Self::Model, rows: &RowsView<'_>, out: &mut [f32]) {
        for i in 0..rows.len().min(out.len()) {
            out[i] = (model.base
                + model
                    .trees
                    .iter()
                    .map(|t| f64::from(Self::tree_score(t, rows.row(i))))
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
    struct Data {
        rows: Vec<Vec<f32>>,
        target: Vec<bool>,
    }
    impl Sample for Data {
        fn len(&self) -> usize {
            self.rows.len()
        }
        fn nf(&self) -> usize {
            self.rows[0].len()
        }
        fn row(&self, i: usize) -> &[f32] {
            &self.rows[i]
        }
        fn unit(&self, i: usize) -> u64 {
            i as u64
        }
        fn is_target(&self, i: usize) -> bool {
            self.target[i]
        }
        fn group(&self, _: usize) -> u32 {
            0
        }
    }
    fn fit_data(data: &Data, learner: &Gbdt) -> GbdtModel {
        let folds = vec![1; data.len()];
        let names = vec!["x".to_string(), "noise".to_string()];
        learner
            .fit(&TrainView::new(data, &folds, 0, None, &names), None, 1)
            .unwrap()
    }
    fn scores(learner: &Gbdt, model: &GbdtModel, data: &Data) -> Vec<f32> {
        let refs: Vec<&[f32]> = data.rows.iter().map(Vec::as_slice).collect();
        let view = RowsView::Refs { rows: &refs };
        let mut out = vec![0.0; refs.len()];
        learner.score(model, &view, &mut out);
        out
    }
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
    #[test]
    fn learns_nonlinear_rule_and_is_deterministic() {
        let rows: Vec<Vec<f32>> = (0..240)
            .map(|i| {
                let x = (i as f32 - 120.0) / 40.0;
                vec![x, ((i * 17) % 23) as f32]
            })
            .collect();
        let target = rows.iter().map(|r| r[0].abs() > 1.0).collect();
        let data = Data { rows, target };
        let learner = Gbdt {
            trees: 40,
            learning_rate: 0.15,
            max_leaves: 15,
            max_depth: 6,
            min_leaf: 3,
            l2: 1.0,
            max_bins: 32,
        };
        let a = scores(&learner, &fit_data(&data, &learner), &data);
        let accuracy = a
            .iter()
            .zip(&data.target)
            .filter(|(s, y)| (**s > 0.0) == **y)
            .count() as f64
            / a.len() as f64;
        assert!(accuracy > 0.9, "accuracy={accuracy}");
        assert_eq!(a, scores(&learner, &fit_data(&data, &learner), &data));
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let one = pool.install(|| fit_data(&data, &learner));
        assert_eq!(a, scores(&learner, &one, &data));
    }
    #[test]
    fn single_class_fails() {
        let data = Data {
            rows: vec![vec![0.0, 1.0], vec![1.0, 2.0]],
            target: vec![true, true],
        };
        let folds = vec![1; 2];
        let names = vec!["x".to_string(), "noise".to_string()];
        let view = TrainView::new(&data, &folds, 0, None, &names);
        assert!(matches!(
            Gbdt::default().fit(&view, None, 1),
            Err(FitError::SingleClass { pos: 2, n: 2 })
        ));
    }
}
