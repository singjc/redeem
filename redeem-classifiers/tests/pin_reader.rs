use std::io::Write;
use tempfile::NamedTempFile;
use redeem_classifiers::io::read_pin_tsv;

#[test]
fn pin_reader_does_not_use_previous_scores_as_features_or_rows() {
    let mut file = NamedTempFile::new().unwrap();
    writeln!(file, "SpecId\tLabel\tXcorr\td_score\tspectrum_q").unwrap();
    writeln!(file, "DefaultDirection\t-\t1\t0\t0").unwrap();
    writeln!(file, "s1\t1\t2\t9\t0.001").unwrap();
    writeln!(file, "s2\t-1\t-1\t8\t0.5").unwrap();
    let data = read_pin_tsv(file.path()).unwrap();
    assert_eq!(data.x.shape(), (2, 1));
    assert_eq!(data.metadata.feature_names, vec!["Xcorr"]);
}
