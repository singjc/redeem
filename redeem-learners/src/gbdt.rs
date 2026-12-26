use rayon::prelude::*;
use redeem_scoring::learn::learner::{FitError, Learner, RowsView, TrainView};
use redeem_scoring::learn::train::Sample;
use redeem_scoring::{Lda, MfnOpts, Svm};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Histogram gradient-boosted trees with logistic loss, grown leaf-wise from an LDA margin.
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Gbdt {
    pub init: String,
    pub subsample: f64,
    pub trees: usize,
    pub learning_rate: f64,
    pub max_leaves: usize,
    pub max_depth: usize,
    pub min_leaf: usize,
    pub l2: f64,
    pub max_bins: usize,
}
/// Defaults are small, regularised trees: on PXD003881 PINs, 100 trees of 31 leaves found
/// 15% fewer PSMs at 1% FDR than the linear start on one run and 4% more on another, while
/// 10 trees of 8 leaves stayed within 6% of it on every run tried.
impl Default for Gbdt {
    fn default() -> Self {
        Self {
            init: "lda".to_string(),
            subsample: 1.0,
            trees: 10,
            learning_rate: 0.1,
            max_leaves: 8,
            max_depth: 8,
            min_leaf: 100,
            l2: 1.0,
            max_bins: 255,
        }
    }
}

/// Trees boosted from a linear margin: an LDA direction calibrated to log-odds (feature
/// weights, then the bias). Starting from it, the trees refine a continuous score rather than
/// relearning the threshold that selected the training targets.
#[derive(Debug, Clone)]
pub struct GbdtModel {
    pub linear: Vec<f64>,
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
fn linear(w: &[f64], row: impl Iterator<Item = f32>) -> f64 {
    let nf = w.len() - 1;
    w[nf]
        + row
            .zip(&w[..nf])
            .map(|(x, w)| f64::from(x) * w)
            .sum::<f64>()
}

/// `(a, b)` fitting `y ~ sigmoid(a * s + b)` by Newton's method, ridge-penalised on `a` so a
/// score that separates the labels keeps a finite slope.
pub(crate) fn calibrate(s: &[f64], y: &[usize]) -> (f64, f64) {
    let (mut a, mut b) = (1.0, 0.0);
    for _ in 0..25 {
        let (mut ga, mut gb, mut haa, mut hab, mut hbb) = (a, 0.0, 1.0, 0.0, 0.0);
        for (&x, &t) in s.iter().zip(y) {
            let p = sigmoid(a * x + b);
            let (g, h) = (p - t as f64, (p * (1.0 - p)).max(1e-12));
            ga += g * x;
            gb += g;
            haa += h * x * x;
            hab += h * x;
            hbb += h;
        }
        let det = haa * hbb - hab * hab;
        if det <= 0.0 {
            break;
        }
        let (da, db) = ((hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det);
        a -= da;
        b -= db;
        if da.abs() + db.abs() < 1e-9 {
            break;
        }
    }
    (a, b)
}

fn gain(g: f64, h: f64, l2: f64) -> f64 {
    g * g / (h + l2)
}
/// Sums of gradients and hessians over one feature's bins: the totals of the leaf.
fn totals(h: &[BinStat]) -> (f64, f64) {
    h.iter().fold((0.0, 0.0), |(g, s), b| (g + b.g, s + b.h))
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

    #[allow(clippy::too_many_arguments)]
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
            let (g, hs) = totals(h);
            let parent = gain(g, hs, self.l2);
            for (b, bin) in h[..nbin.saturating_sub(1)].iter().enumerate() {
                gl += bin.g;
                hl += bin.h;
                nl += bin.n;
                let nr = rows.saturating_sub(nl);
                if nl < min_leaf || nr < min_leaf {
                    continue;
                }
                let (gr, hr) = (g - gl, hs - hl);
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
        raw: &mut [f64],
        train_rows: &[usize],
        columns: &[Vec<f32>],
    ) -> Tree {
        struct Leaf {
            rows: Vec<usize>,
            hist: Vec<BinStat>,
            depth: usize,
            node: usize,
            split: Option<Split>,
        }
        let mut tree = Tree { nodes: Vec::new() };
        let all = train_rows.to_vec();
        let root_hist = self.histogram(&all, bins, n, grad, hess, nf, nbin);
        let root_split = self.best_split(&root_hist, all.len(), nf, nbin);
        let root_value = (-train_rows.iter().map(|&i| grad[i]).sum::<f64>()
            / (train_rows.iter().map(|&i| hess[i]).sum::<f64>() + self.l2)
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
            let leaf = &mut leaves[item.id];
            let (leaf_depth, leaf_node, split) = (leaf.depth, leaf.node, leaf.split);
            let Some(split) = split else {
                continue;
            };
            if leaf_depth >= self.max_depth {
                continue;
            }
            let (leaf_rows, leaf_hist) = (
                std::mem::take(&mut leaf.rows),
                std::mem::take(&mut leaf.hist),
            );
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
                leaves[item.id].rows = leaf_rows;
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
            let value = |h: &[BinStat]| {
                let (g, s) = totals(&h[..nbin]);
                (-g / (s + self.l2) * self.learning_rate) as f32
            };
            let (left_value, right_value) = (value(&left_hist), value(&right_hist));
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
        let mut fitted = vec![false; n];
        for leaf in &leaves {
            let node = &tree.nodes[leaf.node];
            if node.feature == u32::MAX {
                for &r in &leaf.rows {
                    raw[r] += f64::from(node.value);
                    fitted[r] = true;
                }
            }
        }
        if train_rows.len() < n {
            for r in (0..n).filter(|&r| !fitted[r]) {
                let row: Vec<f32> = columns.iter().map(|c| c[r]).collect();
                raw[r] += f64::from(Self::tree_score(&tree, &row));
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
        _warm: Option<&Self::Model>,
        seed: u64,
    ) -> Result<Self::Model, FitError> {
        let (n, pos) = view.counts();
        if pos == 0 || pos == n {
            return Err(FitError::SingleClass { pos, n });
        }
        if self.init != "lda" && self.init != "svm" {
            return Err(FitError::Learner(format!(
                "unknown gbdt init {:?}",
                self.init
            )));
        }
        if !(self.subsample > 0.0 && self.subsample <= 1.0) {
            return Err(FitError::Learner(format!(
                "gbdt subsample must be in (0, 1], got {}",
                self.subsample
            )));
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
        let mut w = if self.init == "svm" {
            Svm {
                opts: MfnOpts::default(),
                cpos: 1.0,
                cneg: 1.0,
            }
            .fit(view, None, seed)?
            .w
        } else {
            Lda.fit(view, None, 0)?.w
        };
        let s: Vec<f64> = (0..n)
            .map(|i| linear(&w, columns.iter().map(|c| c[i])))
            .collect();
        let (a, b) = calibrate(&s, &y);
        w.iter_mut().for_each(|x| *x *= a);
        w[nf] += b;
        let mut raw: Vec<f64> = s.iter().map(|&x| a * x + b).collect();
        let (edges, bins) = self.make_bins(&columns, n);
        let nbin = edges.iter().map(|e| e.len() + 1).max().unwrap_or(1);
        let mut grad = vec![0.0; n];
        let mut hess = vec![0.0; n];
        let mut trees = Vec::with_capacity(self.trees);
        for tree_index in 0..self.trees {
            for i in 0..n {
                let p = sigmoid(raw[i]);
                grad[i] = p - y[i] as f64;
                hess[i] = (p * (1.0 - p)).max(1e-6);
            }
            let rows: Vec<usize> = if self.subsample == 1.0 {
                (0..n).collect()
            } else {
                (0..n)
                    .filter(|&i| {
                        let mut x = seed ^ ((tree_index as u64) << 32) ^ i as u64;
                        x = x.wrapping_add(0x9e3779b97f4a7c15);
                        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
                        let r = (x ^ (x >> 31)) as f64 / (u64::MAX as f64);
                        r < self.subsample
                    })
                    .collect()
            };
            let rows = if rows.is_empty() {
                vec![tree_index % n]
            } else {
                rows
            };
            trees.push(self.grow_tree(
                &edges, &bins, n, &grad, &hess, nf, nbin, &mut raw, &rows, &columns,
            ));
        }
        Ok(GbdtModel { linear: w, trees })
    }
    fn score(&self, model: &Self::Model, rows: &RowsView<'_>, out: &mut [f32]) {
        for i in 0..rows.len().min(out.len()) {
            out[i] = (linear(&model.linear, rows.row(i).iter().copied())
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
            init: "lda".to_string(),
            subsample: 1.0,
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
