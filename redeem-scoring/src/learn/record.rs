//! Records of the fits of the training loop: per fit, the task, learner, fold, round and
//! member, the training rows and positives, the wall time and the bytes of the training arrays
//! the learner built, and one debug summary line per task and round.

/// One fit of the training loop.
#[derive(Debug, Clone)]
pub struct FitRecord {
    pub task: &'static str,
    pub learner: &'static str,
    pub fold: usize,
    pub round: usize,
    pub member: usize,
    pub rows: usize,
    pub positives: usize,
    pub features: usize,
    pub fit_ms: u64,
    /// Bytes of the training arrays the learner built for this fit, as the learner counts
    /// them; not the resident memory of the process.
    pub data_bytes: u64,
}

/// One summary of the fits of a task and round: the task, the round, the number of fits, the
/// total training rows, the slowest fit in milliseconds and the summed training bytes.
type Summary = (&'static str, usize, usize, usize, u64, u64);

/// The records grouped by (task, round), groups in order of first appearance.
fn summarise(records: &[FitRecord]) -> Vec<Summary> {
    let mut out: Vec<Summary> = Vec::new();
    for r in records {
        match out.iter_mut().find(|s| s.0 == r.task && s.1 == r.round) {
            Some(s) => {
                s.2 += 1;
                s.3 += r.rows;
                s.4 = s.4.max(r.fit_ms);
                s.5 += r.data_bytes;
            }
            None => out.push((r.task, r.round, 1, r.rows, r.fit_ms, r.data_bytes)),
        }
    }
    out
}

/// Logs one debug line per (task, round) of `records`.
pub fn log_summary(records: &[FitRecord]) {
    for (task, round, fits, rows, max_ms, bytes) in summarise(records) {
        log::debug!(
            target: "learn",
            "{task} round {round}: {fits} fits on {rows} training rows, slowest {max_ms} ms, {bytes} training bytes"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(round: usize, rows: usize, fit_ms: u64) -> FitRecord {
        FitRecord {
            task: "mbr",
            learner: "gbdt",
            fold: 0,
            round,
            member: 0,
            rows,
            positives: rows / 2,
            features: 3,
            fit_ms,
            data_bytes: 10 * rows as u64,
        }
    }

    #[test]
    fn summary_groups_by_task_and_round() {
        let records = [
            record(0, 10, 5),
            record(0, 20, 3),
            record(1, 30, 7),
            record(1, 40, 9),
        ];
        let s = summarise(&records);
        assert_eq!(s.len(), 2);
        assert_eq!(s.iter().map(|g| g.2).collect::<Vec<_>>(), vec![2, 2]);
        assert_eq!(s[0], ("mbr", 0, 2, 30, 5, 300));
        assert_eq!(s[1], ("mbr", 1, 2, 70, 9, 700));
    }
}
