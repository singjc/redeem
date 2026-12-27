//! In-process Percolator rescoring and its configuration and fold orchestration.

pub mod args;
pub mod cv;
pub mod direction;
pub mod folds;
pub mod merge;

use crate::io::pin::{read_pin, MemLimit, Pin};
use crate::io::write::{write_ordered, write_weights, Results};
use crate::memory::normalize::{score, stdv, Norm};
use crate::percolator::args::{parse, Args};
use crate::percolator::cv::{make_room, train, train_mask, CvConfig};
use crate::percolator::direction::init_directions;
use crate::percolator::folds::folds_by_spectrum;
use crate::percolator::merge::{check_separation, merge_folds};
use crate::stats::pep::{estimate_pi0, pep_from_q};
use crate::stats::scores::{mix_max_q, psm_order, tdc_q, tdc_winners};
use crate::RowId;
use std::collections::HashMap;
use std::path::Path;

use crate::FOLDS;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Tdc,
    MixMax,
    Plain,
}

fn concatenated_search(pin: &Pin) -> bool {
    let mut seen: HashMap<(u64, u64), bool> = HashMap::new();
    for m in &pin.meta {
        let decoy = m.label < 0;
        let key = (m.scan, (m.exp_mass + 0.0).to_bits());
        match seen.get(&key) {
            Some(&first) if first != decoy => return false,
            Some(_) => {}
            None => {
                seen.insert(key, decoy);
            }
        }
    }
    true
}

#[derive(Clone, Debug)]
pub struct PercolatorConfig {
    pub seed: u64,
    pub target: Option<std::path::PathBuf>,
    pub decoy: Option<std::path::PathBuf>,
    pub weights: Option<std::path::PathBuf>,
    pub tdc: bool,
    pub threads: usize,
    pub static_model: bool,
    pub init_weights: Option<std::path::PathBuf>,
    pub overrule: bool,
    pub verbose: u32,
    pub test_fdr: f64,
    pub selection_fdr: f64,
    pub initial_selection_fdr: f64,
    pub pin: Option<std::path::PathBuf>,
}

#[derive(Debug)]
pub struct Percolated {
    pub rows: Vec<usize>,
    pub scores: Vec<f64>,
    pub q: Vec<f64>,
    pub pep: Vec<f64>,
}

impl Percolated {
    pub fn results(&self) -> Results<'_> {
        Results {
            rows: &self.rows,
            scores: &self.scores,
            q: &self.q,
            pep: &self.pep,
        }
    }
}

impl From<Args> for PercolatorConfig {
    fn from(a: Args) -> Self {
        Self {
            seed: a.seed,
            target: Some(a.target),
            decoy: Some(a.decoy),
            weights: a.weights,
            tdc: a.tdc,
            threads: a.threads,
            static_model: a.static_model,
            init_weights: a.init_weights,
            overrule: a.overrule,
            verbose: a.verbose,
            test_fdr: a.test_fdr,
            selection_fdr: a.selection_fdr,
            initial_selection_fdr: a.initial_selection_fdr,
            pin: Some(a.pin),
        }
    }
}

pub fn run(args: &[String], limit: MemLimit) -> Result<(), String> {
    read_and_write(args, limit, |pin, cfg, pool| {
        if !cfg.static_model {
            make_room(pin)?;
        }
        pool.install(|| percolate_with_pool(pin, cfg, pool))
    })
}

/// [`run`] with the per-PSM scores (one per PIN row, higher is better) from `scores` instead
/// of Percolator's training or `--static` weights. Reading the PIN, the input checks,
/// target-decoy competition (`-Y`) or mix-max, q-values, PEP and the result files are
/// `run`'s, so another model (for example one from `redeem-learners`) can stand in for the
/// SVM behind the same command line. `scores` runs on the `--num-threads` pool. Non-finite
/// scores and scores that separate targets from decoys too well fail as Percolator's own do.
pub fn run_scored(
    args: &[String],
    limit: MemLimit,
    scores: impl FnOnce(&Pin, &PercolatorConfig) -> Result<Vec<f64>, String> + Send,
) -> Result<(), String> {
    read_and_write(args, limit, |pin, cfg, pool| {
        pool.install(|| {
            percolate_with(pin, cfg, |is_decoy| {
                let s = scores(pin, cfg)?;
                if let Some(i) = s.iter().position(|x| !x.is_finite()) {
                    return Err(format!("score {} of PSM row {i} is not finite", s[i]));
                }
                if s.len() == is_decoy.len() {
                    check_separation(&s, is_decoy)?;
                }
                Ok(s)
            })
        })
    })
}

fn read_and_write(
    args: &[String],
    limit: MemLimit,
    score: impl FnOnce(&mut Pin, &PercolatorConfig, &rayon::ThreadPool) -> Result<Percolated, String>,
) -> Result<(), String> {
    let cfg = PercolatorConfig::from(parse(args)?);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.threads)
        .build()
        .map_err(|e| format!("thread pool: {e}"))?;
    let pin_path = cfg
        .pin
        .as_ref()
        .ok_or_else(|| "run requires a PIN path".to_string())?;
    let mut pin = pool.install(|| read_pin(pin_path, limit))?;
    let result = score(&mut pin, &cfg, &pool)?;
    write_results_for_config(&pin, &cfg, &result.results())
}

const GIB: f64 = (1u64 << 30) as f64;

pub fn percolate(pin: &Pin, cfg: &PercolatorConfig) -> Result<Percolated, String> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.threads)
        .build()
        .map_err(|e| format!("thread pool: {e}"))?;
    percolate_with_pool(&pin, cfg, &pool)
}

fn percolate_with_pool(
    pin: &Pin,
    cfg: &PercolatorConfig,
    pool: &rayon::ThreadPool,
) -> Result<Percolated, String> {
    if !cfg.static_model && !cfg.tdc {
        return Err("native training needs target-decoy competition: add -Y".to_string());
    }
    percolate_with(pin, cfg, |is_decoy| {
        if cfg.static_model {
            pool.install(|| static_scores(pin, cfg, is_decoy))
        } else {
            pool.install(|| trained_scores(pin, cfg, is_decoy, pool))
        }
    })
}

fn percolate_with(
    pin: &Pin,
    cfg: &PercolatorConfig,
    scores: impl FnOnce(&[bool]) -> Result<Vec<f64>, String>,
) -> Result<Percolated, String> {
    if pin.meta.is_empty() {
        return Err("ERROR: Reading tab file, could not find any PSMs.".to_string());
    }
    let is_decoy: Vec<bool> = pin.meta.iter().map(|m| m.label < 0).collect();
    if is_decoy.iter().all(|&d| d) {
        return Err("Error: no target PSMs were provided.".to_string());
    }
    if !is_decoy.iter().any(|&d| d) {
        return Err("Error: no decoy PSMs were provided.".to_string());
    }
    let mode = if cfg.tdc {
        Mode::Tdc
    } else if concatenated_search(pin) {
        Mode::Plain
    } else {
        Mode::MixMax
    };
    let scores = scores(&is_decoy)?;
    if scores.len() != pin.meta.len() {
        return Err(format!(
            "{} scores for {} PSMs",
            scores.len(),
            pin.meta.len()
        ));
    }
    let result = finish(pin, &is_decoy, &scores, mode)?;
    log::debug!(target: "rescore", "storage budget {:.2} GiB, at most {:.2} GiB reserved at once; {} PSMs x {} features, features {}, texts {}", pin.budget.total() as f64 / GIB, pin.budget.peak() as f64 / GIB, pin.meta.len(), pin.rows.nfeat(), if pin.rows.is_spilled() { "spilled" } else { "in memory" }, if pin.texts.is_spilled() { "spilled" } else { "in memory" });
    Ok(result)
}

fn write_results_for_config(
    pin: &Pin,
    cfg: &PercolatorConfig,
    result: &Results,
) -> Result<(), String> {
    let order = psm_order(&pin.meta, &result.rows, &result.scores, |i| {
        pin.text(i).map(|t| t.psm_id)
    })?;
    let target = cfg
        .target
        .as_ref()
        .ok_or_else(|| "target output path is required".to_string())?;
    let decoy = cfg
        .decoy
        .as_ref()
        .ok_or_else(|| "decoy output path is required".to_string())?;
    write_ordered(
        target,
        decoy,
        &pin.meta,
        &pin.texts,
        &pin.file_names,
        result,
        &order,
    )
}

fn trained_scores(
    pin: &Pin,
    a: &PercolatorConfig,
    is_decoy: &[bool],
    pool: &rayon::ThreadPool,
) -> Result<Vec<f64>, String> {
    let norm = stdv(pin);
    let cfg = CvConfig {
        seed: a.seed,
        overrule: a.overrule,
        verbose: a.verbose,
        test_fdr: a.test_fdr,
        selection_fdr: a.selection_fdr,
        initial_selection_fdr: a.initial_selection_fdr,
        ..CvConfig::default()
    };
    let mut cv = train(pin, &norm, &cfg, pool)?;
    merge_folds(&mut cv, is_decoy, cfg.selection_fdr)?;
    check_separation(&cv.test_scores, is_decoy)?;
    if let Some(path) = &a.weights {
        write_weights(path, &pin.feature_names, &cv.w_norm, &cv.w_raw)?;
    }
    Ok(cv.test_scores)
}

fn read_init_weights(path: &Path, names: &[String]) -> Result<Option<Vec<f64>>, String> {
    let Ok(bytes) = std::fs::read(path) else {
        return Ok(None);
    };
    let text = String::from_utf8_lossy(&bytes);
    let file = path.display();
    let n = names.len() + 1;
    let mut lines = text.lines();
    let mut line_nr = 0usize;
    let mut names_line = "";
    let mut found = false;
    for line in lines.by_ref() {
        line_nr += 1;
        let first = line.as_bytes().first().copied().unwrap_or(0);
        if (first == b'-' || first.is_ascii_digit())
            && line
                .split_ascii_whitespace()
                .all(|t| t.parse::<f64>().is_ok())
        {
            found = true;
            break;
        }
        if !line.is_empty() && first != b'#' {
            names_line = line;
        }
    }
    let raw_line = match lines.next() {
        Some(l) if found => l,
        _ => {
            return Err(format!(
                "ERROR: The weights file {file} has no line of normalized weights followed by a line of raw weights."
            ))
        }
    };
    if !names_line.is_empty() {
        let mut got: Vec<&str> = names_line.split('\t').collect();
        while got
            .last()
            .is_some_and(|c| c.trim_matches([' ', '\r']).is_empty())
        {
            got.pop();
        }
        if let Some(last) = got.last_mut() {
            *last = last.trim_end_matches([' ', '\r']);
        }
        let expected: Vec<&str> = names
            .iter()
            .map(String::as_str)
            .chain(std::iter::once("m0"))
            .collect();
        for ix in 0..got.len().max(expected.len()) {
            if got.get(ix).is_some() && got.get(ix) == expected.get(ix) {
                continue;
            }
            let cell = |v: Option<&&str>| v.map_or("missing".to_string(), |c| format!("\"{c}\""));
            return Err(format!(
                "ERROR: The weights file {file} has {} columns, but the input has {} (its features and m0). Column {} is {} in the weights file and {} in the input. Weights are used by the position of the feature, so the file must come from an input with the same features in the same order.",
                got.len(),
                expected.len(),
                ix + 1,
                cell(got.get(ix)),
                cell(expected.get(ix))
            ));
        }
    }
    let raw: Vec<Option<f64>> = raw_line
        .split_ascii_whitespace()
        .map(|t| t.parse::<f64>().ok().filter(|v| v.is_finite()))
        .collect();
    let bad = raw.iter().any(Option::is_none);
    if bad || raw.len() != n {
        let what = if bad {
            "holds a value that is not a finite number".to_string()
        } else {
            format!("holds {}", raw.len())
        };
        return Err(format!(
            "ERROR: Line {} of the weights file {file} should hold {n} finite raw weights, one per feature and m0, but {what}.",
            line_nr + 1
        ));
    }
    let w: Vec<f64> = raw.into_iter().flatten().collect();
    if n > 1 && w[..n - 1].iter().all(|&v| v == 0.0) {
        return Err(format!(
            "ERROR: Line {} of the weights file {file} gives every feature the weight 0, so these weights cannot order the PSMs.",
            line_nr + 1
        ));
    }
    Ok(Some(w))
}

fn identity(nf: usize) -> Norm {
    Norm {
        mean: vec![0.0; nf],
        inv_sd: vec![1.0; nf],
    }
}

fn static_scores(pin: &Pin, a: &PercolatorConfig, is_decoy: &[bool]) -> Result<Vec<f64>, String> {
    let n = pin.meta.len();
    let nf = pin.rows.nfeat();
    let norm = identity(nf);
    let fold = folds_by_spectrum(&pin.meta, FOLDS, a.seed);
    let test: Vec<Vec<RowId>> = (0..FOLDS)
        .map(|f| {
            (0..n as RowId)
                .filter(|&i| fold[i as usize] as usize == f)
                .collect()
        })
        .collect();
    let mask = train_mask(&fold);
    let path = a.init_weights.as_deref().unwrap_or(Path::new(""));
    let w: Vec<Vec<f64>> = match read_init_weights(path, &pin.feature_names)? {
        Some(ww) => vec![ww; FOLDS],
        None => {
            log::warn!(
                target: "rescore",
                "could not find weights input file {}; using default weights instead",
                path.display()
            );
            init_directions(pin, &norm, &mask, FOLDS, a.initial_selection_fdr, false)?
        }
    };
    let mut scores = vec![0.0f64; n];
    for (rows, wf) in test.iter().zip(&w) {
        for (&i, s) in rows.iter().zip(score(&pin.rows, rows, wf, None)) {
            scores[i as usize] = s;
        }
    }
    for rows in &test {
        let s: Vec<f64> = rows.iter().map(|&i| scores[i as usize]).collect();
        let d: Vec<bool> = rows.iter().map(|&i| is_decoy[i as usize]).collect();
        check_separation(&s, &d)?;
    }
    check_separation(&scores, is_decoy)?;
    if let Some(path) = &a.weights {
        write_weights(path, &pin.feature_names, &w, &w)?;
    }
    Ok(scores)
}

fn finish(pin: &Pin, is_decoy: &[bool], scores: &[f64], mode: Mode) -> Result<Percolated, String> {
    let rows: Vec<usize> = if mode == Mode::Tdc {
        tdc_winners(&pin.meta, scores, |i| pin.text(i).map(|t| t.psm_id))?
    } else {
        (0..scores.len()).collect()
    };
    let s: Vec<f64> = rows.iter().map(|&i| scores[i]).collect();
    let d: Vec<bool> = rows.iter().map(|&i| is_decoy[i]).collect();
    if mode == Mode::Tdc {
        check_separation(&s, &d)?;
    }
    let q = if mode == Mode::MixMax {
        mix_max_q(&s, &d, estimate_pi0(&s, &d))
    } else {
        tdc_q(&s, &d, false)
    };
    let order = psm_order(&pin.meta, &rows, &s, |i| pin.text(i).map(|t| t.psm_id))?;
    let pep = pep_from_q(&order, &s, &q, &d)?;
    Ok(Percolated {
        rows,
        scores: s,
        q,
        pep,
    })
}
