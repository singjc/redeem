use redeem_scoring::MfnOpts;
use redeem_scoring::{read_pin, rescore, Gbdt, Lda, MemLimit, RescoreConfig, Sizing, Svm};
use std::path::PathBuf;

fn pin() -> redeem_scoring::Pin {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/svm_ref.pin");
    read_pin(
        &path,
        MemLimit {
            bytes: 1 << 30,
            spill_dir: std::env::temp_dir(),
            sizing: Sizing::Fixed,
        },
    )
    .unwrap()
}

fn check(result: &redeem_scoring::Scored, n: usize, require_discovery: bool) {
    assert_eq!(result.score.len(), n);
    assert_eq!(result.q.len(), n);
    assert_eq!(result.pep.len(), n);
    assert!(result.q.iter().all(|&x| (0.0..=1.0).contains(&x)));
    assert!(result.pep.iter().all(|&x| (0.0..=1.0).contains(&x)));
    if require_discovery {
        assert!(result.q.iter().any(|&x| x <= 0.01));
    }
}

#[test]
fn rescore_lda_is_bounded_and_deterministic() {
    let p = pin();
    let cfg = RescoreConfig::default();
    let a = rescore(&p, &Lda, &cfg).unwrap();
    let b = rescore(&p, &Lda, &cfg).unwrap();
    check(&a, p.rows.len(), false);
    assert_eq!(a.score, b.score);
    assert_eq!(a.q, b.q);
    assert_eq!(a.pep, b.pep);
}

#[test]
fn rescore_svm_is_bounded_and_deterministic() {
    let p = pin();
    let svm = Svm {
        opts: MfnOpts::default(),
        cpos: 1.0,
        cneg: 2.0,
    };
    let cfg = RescoreConfig::default();
    let a = rescore(&p, &svm, &cfg).unwrap();
    let b = rescore(&p, &svm, &cfg).unwrap();
    check(&a, p.rows.len(), true);
    assert_eq!(a.score, b.score);
    assert_eq!(a.q, b.q);
    assert_eq!(a.pep, b.pep);
}

#[test]
fn rescore_gbdt_is_bounded_and_deterministic() {
    let p = pin();
    let cfg = RescoreConfig {
        iterations: 1,
        ..RescoreConfig::default()
    };
    let a = rescore(&p, &Gbdt::default(), &cfg).unwrap();
    let b = rescore(&p, &Gbdt::default(), &cfg).unwrap();
    check(&a, p.rows.len(), false);
    assert_eq!(a.score, b.score);
    assert_eq!(a.q, b.q);
    assert_eq!(a.pep, b.pep);
    // The svm, lda, and gbdt fixture counts are intentionally only bounded here.
}

#[test]
fn rescore_reset_is_bounded_deterministic_and_seeded() {
    let p = pin();
    let cfg = |seed| RescoreConfig {
        seed,
        reset: true,
        ..RescoreConfig::default()
    };
    let a = rescore(&p, &Lda, &cfg(1)).unwrap();
    let b = rescore(&p, &Lda, &cfg(1)).unwrap();
    check(&a, p.rows.len(), false);
    assert_eq!(a.q, b.q);
    assert_eq!(a.pep, b.pep);
    // The decoy split follows the seed, and RESET differs from plain target-decoy competition.
    assert_ne!(a.q, rescore(&p, &Lda, &cfg(2)).unwrap().q);
    assert_ne!(a.q, rescore(&p, &Lda, &RescoreConfig::default()).unwrap().q);
}
