//! The cross-fit loop in closure form: one fit per (fold, member), each trained on the rows
//! outside its fold by the caller's closure, and the scoring of each fold's held-out rows by
//! that fold's models.

use rayon::prelude::*;

use crate::learn::folds::HashedFolds;

/// Runs `fit(f, m)` for member `m` of each of the `k` folds `f`, in parallel, and returns the
/// fits by fold, members in order. `fit` trains on the rows outside fold `f` and chooses them
/// itself.
pub fn cross_fit_with<M: Send>(
    k: usize,
    members: usize,
    fit: impl Fn(usize, usize) -> M + Sync,
) -> Vec<Vec<M>> {
    let jobs: Vec<(usize, usize)> = (0..k)
        .flat_map(|f| (0..members).map(move |m| (f, m)))
        .collect();
    let fitted: Vec<M> = jobs.par_iter().map(|&(f, m)| fit(f, m)).collect();
    let mut by_fold: Vec<Vec<M>> = (0..k).map(|_| Vec::with_capacity(members)).collect();
    for (&(f, _), m) in jobs.iter().zip(fitted) {
        by_fold[f].push(m);
    }
    by_fold
}

/// For each fold `f` of `folds` with `live(f)`, calls `score(f, at)` with the rows `at`
/// (ascending, of the `n` rows, row `i` with unit `unit(i)`) that fall in fold `f`; a fold
/// without rows is skipped.
pub fn score_held_with(
    folds: &HashedFolds,
    n: usize,
    unit: impl Fn(usize) -> u64,
    live: impl Fn(usize) -> bool,
    mut score: impl FnMut(usize, &[usize]),
) {
    for fold in 0..folds.k.max(1) {
        if !live(fold) {
            continue;
        }
        let at: Vec<usize> = (0..n).filter(|&i| folds.fold_of(unit(i)) == fold).collect();
        if at.is_empty() {
            continue;
        }
        score(fold, &at);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learn::folds::HashMix;

    #[test]
    fn fits_come_back_by_fold_with_members_in_order() {
        let fits = cross_fit_with(3, 2, |f, m| (f, m));
        assert_eq!(
            fits,
            vec![
                vec![(0, 0), (0, 1)],
                vec![(1, 0), (1, 1)],
                vec![(2, 0), (2, 1)]
            ]
        );
    }

    #[test]
    fn every_row_is_scored_once_by_its_own_fold() {
        let folds = HashedFolds {
            k: 3,
            seed: 5,
            mix: HashMix::Splitmix,
        };
        let mut seen = vec![None; 100];
        score_held_with(
            &folds,
            100,
            |i| i as u64,
            |f| f != 1,
            |f, at| {
                for &i in at {
                    assert!(seen[i].is_none());
                    seen[i] = Some(f);
                }
            },
        );
        for (i, s) in seen.iter().enumerate() {
            let f = folds.fold_of(i as u64);
            assert_eq!(*s, (f != 1).then_some(f));
        }
    }
}
