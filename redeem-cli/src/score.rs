use anyhow::{Context, Result};
use plotly::{Histogram, Layout, Plot};
use redeem_scoring::{MemLimit, PercolatorConfig, Sizing};
use report_builder::{Report, ReportSection};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ScoreConfig {
    pub model: serde_json::Value,
    pub model_type: String,
    pub train_fdr: f32,
    pub folds: usize,
    pub max_iterations: usize,
    pub seed: u64,
    pub scale_features: bool,
    pub normalize_scores: bool,
    pub rank_grouping: String,
    pub deduplicate: bool,
    pub progress: bool,
    pub class_pct: Option<(f64, f64)>,
    /// Percolator-RESET FDR control: train on half of the decoys, estimate the FDR with the rest.
    pub reset: bool,
}
impl Default for ScoreConfig {
    fn default() -> Self {
        Self {
            model: serde_json::json!({}),
            model_type: "svm".into(),
            train_fdr: 0.01,
            folds: 3,
            max_iterations: 10,
            seed: 1,
            scale_features: true,
            normalize_scores: false,
            rank_grouping: "percolator".into(),
            deduplicate: false,
            progress: true,
            class_pct: None,
            reset: false,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ScoreResult {
    pub predictions: Vec<Option<f32>>,
    pub qvalues: Vec<Option<f64>>,
    pub peps: Vec<Option<f64>>,
    pub labels: Vec<i8>,
    pub warnings: Vec<String>,
}

pub fn load_score_config<P: AsRef<Path>>(path: P) -> Result<ScoreConfig> {
    let s = std::fs::read_to_string(&path)
        .with_context(|| format!("Failed to read config: {}", path.as_ref().display()))?;
    Ok(serde_json::from_str(&s)?)
}
pub fn score_pin_with_config<P: AsRef<Path>>(pin: P, cfg: P) -> Result<ScoreResult> {
    let c = load_score_config(cfg)?;
    score_pin(pin, &c)
}

pub fn score_pin<P: AsRef<Path>>(pin_path: P, config: &ScoreConfig) -> Result<ScoreResult> {
    if !config.progress {
        redeem_progress::set_enabled(false);
    }
    let temp_path = std::env::temp_dir().join(format!(
        "redeem-score-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    std::fs::create_dir_all(&temp_path)?;
    let pin = redeem_scoring::read_pin(
        pin_path.as_ref(),
        MemLimit {
            bytes: 1 << 30,
            spill_dir: temp_path,
            sizing: Sizing::Fixed,
        },
    )
    .map_err(anyhow::Error::msg)?;
    let mut warnings = Vec::new();
    if config.folds != 3 {
        warnings.push(format!(
            "folds={} is ignored by the native scorer (uses 3 folds)",
            config.folds
        ));
    }
    if !config.scale_features {
        warnings.push("scale_features=false is ignored by the native scorer".into());
    }
    if config.normalize_scores {
        warnings.push("normalize_scores=true is ignored by the native scorer".into());
    }
    if config.class_pct.is_some() {
        warnings.push("class_pct is ignored by the native scorer".into());
    }
    for warning in &warnings {
        log::warn!("{warning}");
    }
    let n = pin.meta.len();
    let mut out = ScoreResult {
        predictions: vec![None; n],
        qvalues: vec![None; n],
        peps: vec![None; n],
        labels: pin.meta.iter().map(|m| m.label).collect(),
        warnings,
    };
    if config.model_type.eq_ignore_ascii_case("lda") {
        score_native(&pin, config, &mut out, n, redeem_scoring::Lda).map_err(anyhow::Error::msg)?;
        return Ok(out);
    }
    if config.model_type.eq_ignore_ascii_case("gbdt") {
        let d = redeem_scoring::Gbdt::default();
        let int = |key: &str, v: usize| {
            config
                .model
                .get(key)
                .and_then(serde_json::Value::as_u64)
                .map_or(v, |x| x as usize)
        };
        let real = |key: &str, v: f64| {
            config
                .model
                .get(key)
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(v)
        };
        let learner = redeem_scoring::Gbdt {
            trees: int("trees", d.trees),
            learning_rate: real("learning_rate", d.learning_rate),
            max_leaves: int("max_leaves", d.max_leaves),
            max_depth: int("max_depth", d.max_depth),
            min_leaf: int("min_leaf", d.min_leaf),
            l2: real("l2", d.l2),
            max_bins: int("max_bins", d.max_bins),
        };
        score_native(&pin, config, &mut out, n, learner).map_err(anyhow::Error::msg)?;
        return Ok(out);
    }
    if config.reset {
        let svm = redeem_scoring::Svm {
            opts: redeem_scoring::MfnOpts::default(),
            cpos: 1.0,
            cneg: 1.0,
        };
        score_native(&pin, config, &mut out, n, svm).map_err(anyhow::Error::msg)?;
        return Ok(out);
    }
    let cfg = PercolatorConfig {
        seed: config.seed,
        target: None,
        decoy: None,
        weights: None,
        tdc: true,
        threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
        static_model: false,
        init_weights: None,
        overrule: false,
        verbose: 0,
        test_fdr: config.train_fdr as f64,
        selection_fdr: config.train_fdr as f64,
        initial_selection_fdr: config.train_fdr as f64,
        pin: None,
    };
    let result = redeem_scoring::percolate(&pin, &cfg).map_err(anyhow::Error::msg)?;
    for (k, &row) in result.rows.iter().enumerate() {
        out.predictions[row] = Some(result.scores[k] as f32);
        out.qvalues[row] = Some(result.q[k]);
        out.peps[row] = Some(result.pep[k]);
    }
    Ok(out)
}

fn score_native<L: redeem_scoring::Learner>(
    pin: &redeem_scoring::Pin,
    config: &ScoreConfig,
    out: &mut ScoreResult,
    n: usize,
    learner: L,
) -> Result<(), String> {
    let result = redeem_scoring::rescore(
        pin,
        &learner,
        &redeem_scoring::RescoreConfig {
            selection_fdr: config.train_fdr as f64,
            iterations: config.max_iterations,
            seed: config.seed,
            reset: config.reset,
        },
    )?;
    for row in 0..n {
        out.predictions[row] = result.score.get(row).copied();
        out.qvalues[row] = result.q.get(row).copied();
        out.peps[row] = result.pep.get(row).copied();
    }
    Ok(())
}
pub fn write_score_output<P: AsRef<Path>>(
    pin_path: P,
    results: &ScoreResult,
    output: Option<P>,
) -> Result<()> {
    let input = std::fs::read_to_string(&pin_path)?;
    let mut lines = input.lines();
    let header = lines.next().context("PIN file is empty")?;
    // Score columns go before Peptide: Proteins is last and may span several cells.
    let peptide = header
        .split('\t')
        .position(|c| c.trim().eq_ignore_ascii_case("peptide"))
        .filter(|&i| i > 0)
        .context("PIN header has no Peptide column")?;
    let splice = |line: &str, cells: &str| {
        let at = line
            .match_indices('\t')
            .nth(peptide - 1)
            .map_or(line.len(), |m| m.0);
        format!("{}\t{cells}{}\n", &line[..at], &line[at..])
    };
    let mut text = splice(header, "d_score\tspectrum_q\tpep");
    let mut row = 0;
    for line in lines.map(|l| l.trim_end_matches('\r')) {
        // The same lines the PIN reader skips: blank and DefaultDirection lines hold no PSM.
        if line.is_empty() {
            continue;
        }
        if line
            .split('\t')
            .next()
            .is_some_and(|c| c.trim().eq_ignore_ascii_case("defaultdirection"))
        {
            text.push_str(&splice(line, "\t\t"));
            continue;
        }
        let cells = match (
            results.predictions.get(row).and_then(|x| *x),
            results.qvalues.get(row).and_then(|x| *x),
            results.peps.get(row).and_then(|x| *x),
        ) {
            (Some(score), Some(q), Some(pep)) => format!(
                "{}\t{}\t{}",
                redeem_scoring::fmt_g(score as f64, 6),
                redeem_scoring::fmt_g(q, 6),
                redeem_scoring::fmt_g(pep, 6)
            ),
            _ => "\t\t".into(),
        };
        text.push_str(&splice(line, &cells));
        row += 1;
    }
    match output {
        Some(path) => std::fs::write(path, text)?,
        None => print!("{text}"),
    }
    Ok(())
}

pub fn write_score_report<P: AsRef<Path>>(results: &ScoreResult, path: P) -> Result<()> {
    let mut report = Report::new(
        "ReDeeM Classifier Report",
        "1",
        None,
        "Classifier scoring summary",
    );
    let mut section = ReportSection::new("Score Distribution");
    let mut targets = Vec::new();
    let mut decoys = Vec::new();
    let mut tq = Vec::new();
    let mut dq = Vec::new();
    for ((score, q), label) in results
        .predictions
        .iter()
        .zip(&results.qvalues)
        .zip(&results.labels)
    {
        if let (Some(score), Some(q)) = (score, q) {
            if *label < 0 {
                decoys.push(*score as f64);
                dq.push(*q);
            } else {
                targets.push(*score as f64);
                tq.push(*q);
            }
        }
    }
    let mut plot = Plot::new();
    plot.add_trace(Histogram::new(targets).name("target"));
    plot.add_trace(Histogram::new(decoys).name("decoy"));
    plot.set_layout(Layout::new().title("d_score by target/decoy"));
    section.add_plot(plot);
    let mut qplot = Plot::new();
    qplot.add_trace(Histogram::new(tq).name("target"));
    qplot.add_trace(Histogram::new(dq).name("decoy"));
    qplot.set_layout(Layout::new().title("q-value by target/decoy"));
    section.add_plot(qplot);
    report.add_section(section);
    report.save_to_file(path.as_ref().to_string_lossy().as_ref())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_cells_go_before_peptide_and_skip_non_psm_lines() {
        let dir = tempfile::tempdir().unwrap();
        let (pin, out) = (dir.path().join("x.pin"), dir.path().join("x.tsv"));
        std::fs::write(
            &pin,
            "SpecId\tLabel\tf\tPeptide\tProteins\nDefaultDirection\t-\t1\n\na\t1\t2\tK.PEP.K\tP1\tP2\nb\t-1\t3\tK.PEP.K\tP3\n",
        )
        .unwrap();
        let results = ScoreResult {
            predictions: vec![Some(1.5), None],
            qvalues: vec![Some(0.01), None],
            peps: vec![Some(0.5), None],
            ..Default::default()
        };
        write_score_output(&pin, &results, Some(&out)).unwrap();
        assert_eq!(
            std::fs::read_to_string(&out).unwrap(),
            "SpecId\tLabel\tf\td_score\tspectrum_q\tpep\tPeptide\tProteins\n\
             DefaultDirection\t-\t1\t\t\t\n\
             a\t1\t2\t1.5\t0.01\t0.5\tK.PEP.K\tP1\tP2\n\
             b\t-1\t3\t\t\t\tK.PEP.K\tP3\n"
        );
    }
}
