use redeem_classifiers::math::Array1;
use redeem_classifiers::stats::tdc;

#[test]
fn tdc_processes_tied_scores_as_one_block() {
    let scores = Array1::from_vec(vec![0.0, 0.0, 0.0, -1.0]);
    let targets = Array1::from_vec(vec![true, true, false, true]);
    let q = tdc(&scores, &targets, true).unwrap();
    assert_eq!(q[0], q[1]);
    assert_eq!(q[1], q[2]);
    assert!(q[0] > 0.01);
}
