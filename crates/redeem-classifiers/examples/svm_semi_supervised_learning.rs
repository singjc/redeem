use anyhow::Result;
use redeem_classifiers::config::ModelConfig;
use redeem_classifiers::data_handling::{PsmMetadata, RankGrouping};
use redeem_classifiers::math::{Array1, Array2};
use redeem_classifiers::psm_scorer::SemiSupervisedLearner;

fn main() -> Result<()> {
    let x = Array2::from_shape_vec(
        (6, 2),
        vec![
            2.0, 2.0, 1.5, 1.8, 1.0, 1.2, -1.0, -1.1, -1.5, -1.4, -2.0, -1.8,
        ],
    )?;
    let y = Array1::from_vec(vec![1, 1, 1, -1, -1, -1]);
    let metadata = PsmMetadata {
        spec_id: (0..6).map(|i| i.to_string()).collect(),
        file_id: vec![0; 6],
        feature_names: vec!["feature_1".into(), "feature_2".into()],
        scan_nr: None,
        exp_mass: None,
    };
    let mut learner = SemiSupervisedLearner::new(
        ModelConfig::default(),
        0.01,
        3,
        3,
        None,
        false,
        false,
        RankGrouping::Percolator,
        7,
    );
    let (scores, _) = learner.fit(x, y, metadata)?;
    println!("scores: {:?}", scores.to_vec());
    Ok(())
}
