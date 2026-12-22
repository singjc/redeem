use redeem_classifiers::config::ModelConfig;
use redeem_classifiers::data_handling::{PsmMetadata, RankGrouping};
use redeem_classifiers::math::{Array1, Array2};
use redeem_classifiers::psm_scorer::SemiSupervisedLearner;

fn run(seed: u64) -> Vec<f32> {
    let x = Array2::from_shape_vec(
        (12, 2),
        (0..12)
            .flat_map(|i| {
                let z = if i < 6 {
                    2.0 + i as f32 * 0.1
                } else {
                    -2.0 - i as f32 * 0.1
                };
                [z, z * 0.8]
            })
            .collect(),
    )
    .unwrap();
    let y = Array1::from_vec(vec![1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1]);
    let metadata = PsmMetadata {
        spec_id: (0..12).map(|i| i.to_string()).collect(),
        file_id: vec![0; 12],
        feature_names: vec!["a".into(), "b".into()],
        scan_nr: None,
        exp_mass: None,
    };
    let mut learner = SemiSupervisedLearner::new(
        ModelConfig::default(),
        1.0,
        3,
        2,
        None,
        false,
        false,
        RankGrouping::Percolator,
        seed,
    );
    learner.fit(x, y, metadata).unwrap().0.to_vec()
}

#[test]
fn same_seed_produces_identical_scores() {
    assert_eq!(run(42), run(42));
}
