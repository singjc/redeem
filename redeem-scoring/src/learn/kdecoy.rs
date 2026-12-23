//! k-decoy q-value walks: decoys of the scaled families estimate wrong targets k decoys to one,
//! decoys of the counted families one to one, and the q-value at a score is
//! `(d + 1) / (k t) + d_counted / t` over the rows at or above it, made monotone.

use crate::learn::walk::Steps;

/// Role of a family in a k-decoy walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Targets.
    Target,
    /// Decoys counted against the targets with the ratio k of their total to the targets.
    Scaled,
    /// Decoys counted one to one.
    Counted,
    /// Rows the walk leaves out.
    Ignored,
}

/// The rows of `n` whose family has role `r`.
pub fn by_role<const F: usize>(roles: &[Role; F], n: &[usize; F], r: Role) -> usize {
    (0..F).filter(|&f| roles[f] == r).map(|f| n[f]).sum()
}

/// One walk: the role of each of the `F` families, and whether it keeps every step when
/// thresholds are given (else only the steps where its q-value crosses one).
#[derive(Debug, Clone, Copy)]
pub struct KdecoySpec<const F: usize> {
    pub roles: [Role; F],
    pub whole: bool,
}

/// `W` k-decoy walks over the same visits, one per [`KdecoySpec`].
pub struct StepsBuilder<const F: usize, const W: usize> {
    walks: [Option<KdecoyWalk<F>>; W],
}

struct KdecoyWalk<const F: usize> {
    roles: [Role; F],
    k: f64,
    t: usize,
    d: usize,
    d_id: usize,
    running: f64,
    steps: Steps,
    only_at: Option<Vec<f64>>,
}

impl<const F: usize, const W: usize> StepsBuilder<F, W> {
    /// Walks over families with `totals` rows each. A walk without targets or without scaled
    /// decoys is none. With `thresholds`, a walk that is not whole keeps its first step and the
    /// steps where its q-value falls to or below a threshold.
    pub fn new(totals: [usize; F], specs: [KdecoySpec<F>; W], thresholds: Option<&[f64]>) -> Self {
        Self {
            walks: specs.map(|spec| {
                let total = |r: Role| {
                    (0..F)
                        .filter(|&f| spec.roles[f] == r)
                        .map(|f| totals[f])
                        .sum::<usize>()
                };
                let targets = total(Role::Target);
                let decoys = total(Role::Scaled);
                (targets > 0 && decoys > 0).then(|| KdecoyWalk {
                    roles: spec.roles,
                    k: decoys as f64 / targets as f64,
                    t: targets,
                    d: decoys,
                    d_id: total(Role::Counted),
                    running: 1.0,
                    steps: Steps::default(),
                    only_at: thresholds.filter(|_| !spec.whole).map(<[f64]>::to_vec),
                })
            }),
        }
    }

    /// Visits score `c` with `at[f]` rows of family `f` at it.
    pub fn visit(&mut self, c: f32, at: [usize; F]) {
        for w in self.walks.iter_mut().flatten() {
            let kept = |f: usize| w.roles[f] != Role::Ignored;
            if !(0..F).any(|f| kept(f) && at[f] > 0) {
                continue;
            }
            let tf = w.t.max(1) as f64;
            let v = ((w.d + 1) as f64 / (w.k * tf) + w.d_id as f64 / tf).min(1.0);
            if v < w.running || w.steps.at.is_empty() {
                let before = w.running;
                w.running = w.running.min(v);
                let kept = match &w.only_at {
                    None => true,
                    Some(ts) => {
                        w.steps.at.is_empty() || ts.iter().any(|&t| w.running <= t && before > t)
                    }
                };
                if kept {
                    w.steps.at.push(c);
                    w.steps.q.push(w.running);
                }
            }
            for (f, &n) in at.iter().enumerate() {
                match w.roles[f] {
                    Role::Ignored => continue,
                    Role::Target => w.t -= n,
                    Role::Counted => w.d_id -= n,
                    Role::Scaled => w.d -= n,
                }
            }
        }
    }

    /// The steps of each walk.
    pub fn finish(self) -> [Option<Steps>; W] {
        self.walks.map(|w| w.map(|w| w.steps))
    }
}
