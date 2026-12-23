//! Large-study spill gate: one synthetic PIN rescored under three storage budgets, at 1 and at
//! 8 threads. Arm A holds everything in memory, arm B spills the features, the texts and the
//! training rows to disk, arm C spills the features and texts but keeps the training rows in
//! memory in the compact coded layout. Every arm must give the same bits and the same bytes,
//! and the bytes are pinned, so a refactor that moves every arm alike is caught too.

use redeem_scoring::{read_pin, run, stdv, train, CvConfig, MemLimit, Rows, Sizing};
use std::io::{BufWriter, Write};
use std::path::Path;

/// FNV-1a digest of fold, `w_norm`, `w_raw` and `test_scores` bits of the 1.5 M-row study.
const SPILL_CV_DIGEST: u64 = 0x45361b945fe3b232;

/// (target rows, decoy rows, FNV-1a digest of the target, decoy and weights files) of the
/// 1.5 M-row study.
const SPILL_FILES: (usize, usize, u64) = (362681, 137319, 0x87888c02835ce809);

const FILES: u64 = 40;
const RANKS: u64 = 3;
const CONTINUOUS: usize = 12;
const INTEGERS: usize = 10;
const NEAR_CONSTANT: usize = 4;
const BINARY: usize = 2;
const TRUE_SHARE: f64 = 0.45;

/// Arm A: far more than the study needs.
const ARM_A_BYTES: u64 = 64 << 30;

/// Arm B: less than one coded row of every decoy, so the training rows go to disk.
const ARM_B_BYTES: u64 = 16 << 20;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 11
    }

    fn unit(&mut self) -> f64 {
        (self.next() as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn noise(&mut self) -> f64 {
        self.unit() + self.unit() + self.unit() - 1.5
    }
}

fn letters(mut i: u64) -> String {
    const ALPHABET: &[u8] = b"ACDEFGHKMNPQRSTVWY";
    let mut s = String::new();
    loop {
        s.push(ALPHABET[(i % 18) as usize] as char);
        i /= 18;
        if i == 0 {
            return s;
        }
    }
}

/// Writes the synthetic study: `spectra` spectra in `FILES` files, `RANKS` rows each, about
/// 45 % of the spectra with a correct target at rank 1 and every other row a target or a decoy
/// at random. Features: `CONTINUOUS` real-valued, `INTEGERS` integer-valued with at most 200
/// values, `NEAR_CONSTANT` almost always 0, `BINARY` 0/1. Peptides are drawn from
/// `spectra * 4 / 5` sequences, so they repeat across spectra and charges.
fn write_study(path: &Path, spectra: u64) {
    let file = std::fs::File::create(path).unwrap();
    let mut w = BufWriter::with_capacity(8 << 20, file);
    let mut header = String::from("SpecId\tLabel\tScanNr\tExpMass\tFileName");
    for j in 0..CONTINUOUS {
        header.push_str(&format!("\tc{j}"));
    }
    for j in 0..INTEGERS {
        header.push_str(&format!("\ti{j}"));
    }
    for j in 0..NEAR_CONSTANT {
        header.push_str(&format!("\tk{j}"));
    }
    for j in 0..BINARY {
        header.push_str(&format!("\tb{j}"));
    }
    header.push_str("\tPeptide\tProteins\n");
    w.write_all(header.as_bytes()).unwrap();
    let weights = [1.2, 0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0];
    let peptides = (spectra * 4 / 5).max(1);
    let mut g = Lcg(0x5eed_5011);
    let mut line = String::with_capacity(512);
    for s in 0..spectra {
        let file = s % FILES;
        let scan = s / FILES + 1;
        let mass = 800.0 + 3000.0 * g.unit();
        let has_true = g.unit() < TRUE_SHARE;
        for r in 0..RANKS {
            let correct = has_true && r == 0;
            let decoy = !correct && g.unit() < 0.5;
            let shift = if correct { 1.0 } else { 0.0 };
            let pep = g.below(peptides);
            line.clear();
            let label = if decoy { -1 } else { 1 };
            line.push_str(&format!(
                "f{file}_s{scan}_r{}\t{label}\t{scan}\t{mass:.4}\tfile{file}",
                r + 1
            ));
            for &a in &weights {
                let v = g.noise() + a * shift - 0.15 * r as f64;
                line.push_str(&format!("\t{v:.4}"));
            }
            let clamp = |v: f64, lo: i64, hi: i64| (v.round() as i64).clamp(lo, hi);
            let ints = [
                clamp(12.0 + 25.0 * shift + 16.0 * g.noise(), 0, 199),
                7 + (pep % 34) as i64,
                2 + g.below(3) as i64,
                g.below(3) as i64,
                r as i64 + 1,
                g.below(4) as i64 - 1,
                clamp(2.0 + 6.0 * shift + 6.0 * g.noise(), 0, 30),
                clamp(2.0 + 7.0 * shift + 6.0 * g.noise(), 0, 30),
                g.below(4) as i64,
                clamp((16.0 - 12.0 * shift) * g.noise(), -20, 20),
            ];
            for v in ints {
                line.push_str(&format!("\t{v}"));
            }
            for rare in [1000, 1000, 2000, 5000] {
                let v = u8::from(g.below(rare) == 0);
                line.push_str(&format!("\t{v}"));
            }
            let enz_c = g.unit() < if correct { 0.95 } else { 0.6 };
            let enz_n = g.unit() < 0.9;
            line.push_str(&format!("\t{}\t{}", u8::from(enz_n), u8::from(enz_c)));
            if decoy {
                line.push_str(&format!("\tR.{}TPEP.K\tdecoy_P{}\n", letters(pep), pep / 4));
            } else {
                line.push_str(&format!("\tK.PEPT{}.R\tP{}\n", letters(pep), pep / 4));
            }
            w.write_all(line.as_bytes()).unwrap();
        }
    }
    w.flush().unwrap();
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    A,
    B,
    C,
}

fn limit(bytes: u64, dir: &Path) -> MemLimit {
    MemLimit {
        bytes,
        spill_dir: dir.to_path_buf(),
        sizing: Sizing::Fixed,
    }
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

/// The budget of each arm. Arm C's is what every PSM keeps in memory (measured on a read under
/// arm A) plus 7/8 of one normalised f32 row per decoy: every iteration's training rows hold
/// every decoy, so they never fit as f32 rows, while their coded rows (half as wide) fit as
/// long as the positives number less than 3/4 of the decoys.
fn budgets(pin_path: &Path, dir: &Path) -> [(Arm, u64); 3] {
    let spill = dir.join("measure");
    std::fs::create_dir_all(&spill).unwrap();
    let pin = pool(8)
        .install(|| read_pin(pin_path, limit(ARM_A_BYTES, &spill)))
        .unwrap();
    assert!(!pin.rows.is_spilled() && !pin.texts.is_spilled());
    let n = pin.meta.len() as u64;
    let held = pin.budget.total() - pin.budget.available();
    let stores = n * pin.rows.nfeat() as u64 * 4 + pin.texts.bytes();
    let per_row = held
        .checked_sub(stores)
        .expect("the budget holds the stores of a PIN read in memory");
    let decoys = pin.meta.iter().filter(|m| m.label < 0).count() as u64;
    let f32_row = Rows::bytes_for(1, pin.rows.nfeat());
    let c = per_row + decoys * f32_row * 7 / 8;
    assert!(ARM_B_BYTES < c && c < Rows::bytes_for(pin.meta.len(), pin.rows.nfeat()));
    [(Arm::A, ARM_A_BYTES), (Arm::B, ARM_B_BYTES), (Arm::C, c)]
}

struct Trained {
    arm: Arm,
    threads: usize,
    features_spilled: bool,
    texts_spilled: bool,
    rows_on_disk: bool,
    rows_coded: bool,
    fold: Vec<u8>,
    weights: Vec<u64>,
    scores: Vec<u64>,
}

fn train_arm(pin_path: &Path, dir: &Path, arm: Arm, bytes: u64, threads: usize) -> Trained {
    let spill = dir.join(format!("train-{arm:?}-{threads}"));
    std::fs::create_dir_all(&spill).unwrap();
    let p = pool(threads);
    let pin = p
        .install(|| read_pin(pin_path, limit(bytes, &spill)))
        .unwrap();
    let norm = p.install(|| stdv(&pin));
    let cv = train(&pin, &norm, &CvConfig::default(), &p).unwrap();
    let weights = cv
        .w_norm
        .iter()
        .chain(&cv.w_raw)
        .flatten()
        .map(|v| v.to_bits())
        .collect();
    Trained {
        arm,
        threads,
        features_spilled: pin.rows.is_spilled(),
        texts_spilled: pin.texts.is_spilled(),
        rows_on_disk: cv.rows_on_disk,
        rows_coded: cv.rows_coded,
        fold: cv.fold,
        weights,
        scores: cv.test_scores.iter().map(|v| v.to_bits()).collect(),
    }
}

struct Files {
    arm: Arm,
    threads: usize,
    target: Vec<u8>,
    decoy: Vec<u8>,
    weights: Vec<u8>,
}

fn run_arm(pin_path: &Path, dir: &Path, arm: Arm, bytes: u64, threads: usize) -> Files {
    let out = dir.join(format!("run-{arm:?}-{threads}"));
    std::fs::create_dir_all(&out).unwrap();
    let target = out.join("out.target.psms");
    let decoy = out.join("out.decoy.psms");
    let weights = out.join("out.weights");
    let s = |p: &Path| p.to_string_lossy().into_owned();
    let args: Vec<String> = vec![
        "--seed".into(),
        "1".into(),
        "--results-psms".into(),
        s(&target),
        "--decoy-results-psms".into(),
        s(&decoy),
        "--weights".into(),
        s(&weights),
        "--only-psms".into(),
        "-Y".into(),
        "--num-threads".into(),
        threads.to_string(),
        s(pin_path),
    ];
    run(&args, limit(bytes, &out)).unwrap();
    Files {
        arm,
        threads,
        target: std::fs::read(&target).unwrap(),
        decoy: std::fs::read(&decoy).unwrap(),
        weights: std::fs::read(&weights).unwrap(),
    }
}

/// Fails at the first position where `got` differs from `want`, naming both arms.
fn same<T: PartialEq + std::fmt::Debug>(what: &str, who: &str, want: &[T], got: &[T]) {
    assert_eq!(want.len(), got.len(), "{what}: {who} has another length");
    if let Some(i) = want.iter().zip(got).position(|(a, b)| a != b) {
        panic!(
            "{what}: {who} differs first at {i}: {:?} vs {:?}",
            want[i], got[i]
        );
    }
}

fn check_path(t: &Trained) {
    let who = format!("arm {:?} at {} threads", t.arm, t.threads);
    let want = match t.arm {
        Arm::A => (false, false, false, false),
        Arm::B => (true, true, true, false),
        Arm::C => (true, true, false, true),
    };
    let got = (
        t.features_spilled,
        t.texts_spilled,
        t.rows_on_disk,
        t.rows_coded,
    );
    assert_eq!(
        got, want,
        "{who}: (features spilled, texts spilled, training rows on disk, training rows coded) is not the arm's path"
    );
}

fn cv_digest(t: &Trained) -> u64 {
    let mut h = fnv(FNV_OFFSET, &t.fold);
    for v in t.weights.iter().chain(&t.scores) {
        h = fnv(h, &v.to_le_bytes());
    }
    h
}

fn files_golden(f: &Files) -> (usize, usize, u64) {
    let rows = |b: &[u8]| b.iter().filter(|&&c| c == b'\n').count().saturating_sub(1);
    let mut h = fnv(FNV_OFFSET, &f.target);
    h = fnv(h, &f.decoy);
    h = fnv(h, &f.weights);
    (rows(&f.target), rows(&f.decoy), h)
}

/// Every arm at 1 and at 8 threads, through `train` (bits and paths) and through `run`
/// (result files). With `parallel`, each one-thread job runs on its own thread while the
/// eight-thread jobs run one after another on another thread, so at most one job holds an
/// eight-thread pool; otherwise every job runs in turn.
fn run_jobs(
    pin_path: &Path,
    dir: &Path,
    arms: &[(Arm, u64); 3],
    parallel: bool,
) -> (Vec<Trained>, Vec<Files>) {
    let jobs: Vec<(Arm, u64, usize)> = [1usize, 8]
        .iter()
        .flat_map(|&t| arms.iter().map(move |&(a, b)| (a, b, t)))
        .collect();
    let one = |&(a, b, t): &(Arm, u64, usize)| {
        (
            train_arm(pin_path, dir, a, b, t),
            run_arm(pin_path, dir, a, b, t),
        )
    };
    let done: Vec<(Trained, Files)> = if parallel {
        std::thread::scope(|sc| {
            let wide = sc.spawn(|| jobs.iter().filter(|j| j.2 > 1).map(one).collect::<Vec<_>>());
            let narrow: Vec<_> = jobs
                .iter()
                .filter(|j| j.2 == 1)
                .map(|&(a, b, t)| {
                    (
                        sc.spawn(move || train_arm(pin_path, dir, a, b, t)),
                        sc.spawn(move || run_arm(pin_path, dir, a, b, t)),
                    )
                })
                .collect();
            let mut out: Vec<(Trained, Files)> = narrow
                .into_iter()
                .map(|(t, f)| (t.join().unwrap(), f.join().unwrap()))
                .collect();
            out.extend(wide.join().unwrap());
            out
        })
    } else {
        jobs.iter().map(one).collect()
    };
    assert_eq!(done.len(), jobs.len());
    done.into_iter().unzip()
}

/// A pinned value and the name of its constant.
type Pin<'a, T> = (&'a str, T);

/// (target rows, decoy rows, digest of the target, decoy and weights files).
type FilesDigest = (usize, usize, u64);

/// Runs every spill arm on a study of `spectra` spectra and checks they give the same bytes;
/// with `pins`, also checks the cross-validation and file digests against the pinned values.
fn spill_study(spectra: u64, parallel: bool, pins: Option<(Pin<u64>, Pin<FilesDigest>)>) {
    let dir = tempfile::tempdir().unwrap();
    let pin_path = dir.path().join("study.pin");
    write_study(&pin_path, spectra);
    let arms = budgets(&pin_path, dir.path());
    let (trained, files) = run_jobs(&pin_path, dir.path(), &arms, parallel);
    let cv_got = cv_digest(&trained[0]);
    let files_got = files_golden(&files[0]);
    eprintln!(
        "digests: cv {cv_got:#018x}, files ({}, {}, {:#018x})",
        files_got.0, files_got.1, files_got.2
    );
    for t in &trained {
        check_path(t);
    }
    let r = &trained[0];
    for t in &trained[1..] {
        let who = format!(
            "arm {:?} at {} threads vs arm {:?} at {} threads",
            t.arm, t.threads, r.arm, r.threads
        );
        same("fold", &who, &r.fold, &t.fold);
        same("weight bits", &who, &r.weights, &t.weights);
        same("test score bits", &who, &r.scores, &t.scores);
    }
    let f0 = &files[0];
    for f in &files[1..] {
        let who = format!(
            "arm {:?} at {} threads vs arm {:?} at {} threads",
            f.arm, f.threads, f0.arm, f0.threads
        );
        same("target psms bytes", &who, &f0.target, &f.target);
        same("decoy psms bytes", &who, &f0.decoy, &f.decoy);
        same("weights bytes", &who, &f0.weights, &f.weights);
    }
    let Some((cv_pin, files_pin)) = pins else {
        return;
    };
    assert_eq!(
        cv_got, cv_pin.1,
        "pin: const {}: u64 = {cv_got:#018x};",
        cv_pin.0
    );
    assert_eq!(
        files_got, files_pin.1,
        "pin: const {}: (usize, usize, u64) = ({}, {}, {:#018x});",
        files_pin.0, files_got.0, files_got.1, files_got.2
    );
}

#[test]
fn a_large_study_gives_the_same_bytes_in_memory_coded_and_on_disk() {
    spill_study(
        500_000,
        true,
        Some((
            ("SPILL_CV_DIGEST", SPILL_CV_DIGEST),
            ("SPILL_FILES", SPILL_FILES),
        )),
    );
}

#[test]
#[ignore = "20 M PSMs, one job at a time; run on a large machine"]
fn a_twenty_million_row_study_gives_the_same_bytes_in_memory_coded_and_on_disk() {
    spill_study(6_666_667, false, None);
}
