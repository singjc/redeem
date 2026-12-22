//! Byte-level parity guard for every peptidoform the featurizer accepted before
//! exact corpus PTM chemistry was added. The pinned digest was produced by the
//! pre-change featurizer (develop fcd9a6d); any drift in legacy tensors fails.

use redeem_foundation_featurizer::{
    FoundationFeaturizerConfig, FoundationModification, FoundationModificationSite,
    PeptideGraphFeaturizer, PeptidoformInput,
};

const LEGACY_DIGEST: u64 = 0xffe8_0d73_7cc1_69c0;

include!("support/legacy_peptides.rs");

#[test]
fn legacy_inputs_are_byte_identical_to_pre_exact_ptm_featurizer() {
    let featurizer = PeptideGraphFeaturizer::new(FoundationFeaturizerConfig::default()).unwrap();
    let peptides = legacy_peptides();
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for peptide in &peptides {
        let batch = featurizer
            .featurize_data(std::slice::from_ref(peptide))
            .unwrap_or_else(|error| panic!("legacy input {peptide:?} rejected: {error}"));
        for value in batch
            .atom_features
            .iter()
            .chain(&batch.adjacency)
            .chain(&batch.atom_mask)
            .chain(&batch.residue_mask)
        {
            fnv(&mut hash, &value.to_bits().to_le_bytes());
        }
        for value in &batch.residue_ids {
            fnv(&mut hash, &value.to_le_bytes());
        }
    }
    assert_eq!(peptides.len(), 1 + 20 * (1 + 7 * 3 + 10) + 1);
    assert_eq!(hash, LEGACY_DIGEST, "legacy digest drifted: {hash:#018x}");
}
