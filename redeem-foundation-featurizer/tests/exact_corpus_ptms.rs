//! Featurizer-level contract for exact corpus PTM chemistry (UniMod 28, 34, 36,
//! 37, 121, 188, 259, 267): supported sites become real atoms with no pseudo-mass
//! node, unsupported or ambiguous sites are rejected, and SILAC labels change only
//! the isotope-aware atomic-mass feature.

use redeem_foundation_featurizer::{
    common_unimod_definition, FoundationFeaturizerConfig, FoundationModification,
    FoundationModificationSite, FoundationTensorBatch, PeptideGraphFeaturizer, PeptidoformInput,
};

const A: usize = 24;
const F: usize = 12;
const L: usize = 64;

fn unimod(site: FoundationModificationSite, index: usize, id: u32) -> FoundationModification {
    let mass = common_unimod_definition(id).unwrap().mass_delta;
    FoundationModification::unimod(site, index, id, mass)
}

fn residue(index: usize, id: u32) -> FoundationModification {
    unimod(FoundationModificationSite::Residue(index), index, id)
}

fn featurize(
    sequence: &str,
    modifications: Vec<FoundationModification>,
) -> Result<FoundationTensorBatch, String> {
    let featurizer = PeptideGraphFeaturizer::new(FoundationFeaturizerConfig::default()).unwrap();
    featurizer
        .featurize_data(&[PeptidoformInput {
            sequence: sequence.into(),
            modifications,
        }])
        .map_err(|error| error.to_string())
}

fn atom_count(batch: &FoundationTensorBatch, residue_index: usize) -> usize {
    batch.atom_mask[residue_index * A..(residue_index + 1) * A]
        .iter()
        .filter(|value| **value > 0.0)
        .count()
}

fn feature(batch: &FoundationTensorBatch, residue_index: usize, atom: usize, f: usize) -> f32 {
    batch.atom_features[(residue_index * A + atom) * F + f]
}

/// Pseudo-mass nodes are the only atoms with atomic-number feature 0.
fn pseudo_atoms(batch: &FoundationTensorBatch) -> usize {
    (0..L * A)
        .filter(|&slot| batch.atom_mask[slot] > 0.0 && batch.atom_features[slot * F] == 0.0)
        .count()
}

#[test]
fn supported_corpus_ptms_featurize_as_exact_atoms() {
    let cases: Vec<(&str, Vec<FoundationModification>, usize, usize)> = vec![
        // (sequence, modifications, modified residue index, expected atom delta)
        ("AAVVKFHPIQGHR", vec![residue(4, 121)], 4, 8),
        ("AAAGAGSAALK", vec![residue(10, 34)], 10, 1),
        ("AEVSDVGNAILDGAK", vec![residue(14, 36)], 14, 2),
        ("AEVKQR", vec![residue(3, 37)], 3, 3),
        (
            "AAGEQVSNMFDTILVLDFGSQYSHLITR",
            vec![residue(3, 34), residue(10, 34)],
            3,
            1,
        ),
        (
            "QPEPTIDEK",
            vec![unimod(FoundationModificationSite::NTerm, 0, 28)],
            0,
            usize::MAX,
        ),
        ("QPEPTIDEK", vec![residue(0, 28)], 0, usize::MAX),
        ("AAAAAAALQAK", vec![residue(10, 259)], 10, 0),
        ("AAAAAAAAGAFAGR", vec![residue(13, 267)], 13, 0),
        ("PEPTIDEKR", vec![residue(7, 188), residue(8, 188)], 7, 0),
        (
            "LGGKAAR",
            vec![residue(3, 259), residue(3, 121), residue(6, 267)],
            3,
            8,
        ),
    ];
    for (sequence, modifications, index, delta) in cases {
        let light = featurize(sequence, Vec::new()).unwrap();
        let batch = featurize(sequence, modifications.clone())
            .unwrap_or_else(|error| panic!("{sequence} {modifications:?}: {error}"));
        assert_eq!(
            pseudo_atoms(&batch),
            0,
            "{sequence}: exact PTMs must not add pseudo nodes"
        );
        if delta == usize::MAX {
            assert_eq!(
                atom_count(&batch, index),
                atom_count(&light, index) - 1,
                "pyro-Glu loses N"
            );
        } else {
            assert_eq!(
                atom_count(&batch, index),
                atom_count(&light, index) + delta,
                "{sequence}"
            );
        }
    }
}

#[test]
fn pyro_glu_annotations_on_terminus_or_residue_zero_are_identical() {
    let n_term = featurize(
        "QPEPTIDEK",
        vec![unimod(FoundationModificationSite::NTerm, 0, 28)],
    )
    .unwrap();
    let residue_zero = featurize("QPEPTIDEK", vec![residue(0, 28)]).unwrap();
    assert_eq!(n_term, residue_zero);
}

#[test]
fn silac_heavy_residue_changes_only_atom_mass_features() {
    let light = featurize("AAAAAAALQAK", Vec::new()).unwrap();
    let heavy = featurize("AAAAAAALQAK", vec![residue(10, 259)]).unwrap();
    assert_eq!(light.adjacency, heavy.adjacency);
    assert_eq!(light.atom_mask, heavy.atom_mask);
    assert_eq!(light.residue_ids, heavy.residue_ids);
    let mut changed = Vec::new();
    for (slot, (l, h)) in light
        .atom_features
        .iter()
        .zip(&heavy.atom_features)
        .enumerate()
    {
        if l.to_bits() != h.to_bits() {
            changed.push(slot);
        }
    }
    // Lysine: 6 carbons + 2 nitrogens relabelled; only feature 1 (mass) of residue 10.
    assert_eq!(changed.len(), 8);
    assert!(changed
        .iter()
        .all(|slot| slot % F == 1 && slot / (A * F) == 10));
    let carbon_13 = feature(&heavy, 10, 1, 1); // C-alpha
    assert_eq!(carbon_13, (12.011f32 + 1.003_354_8) / 80.0);
    let shift: f32 = (0..A)
        .map(|atom| (feature(&heavy, 10, atom, 1) - feature(&light, 10, atom, 1)) * 80.0)
        .sum();
    assert!((shift - 8.014_199).abs() < 1.0e-3, "{shift}");
}

#[test]
fn unsupported_or_ambiguous_corpus_sites_are_rejected() {
    let rejected: Vec<(&str, Vec<FoundationModification>)> = vec![
        ("ATERRELLEK", vec![residue(3, 36)]), // ADMA vs SDMA
        ("ATERRELLEK", vec![residue(4, 34)]), // omega vs delta MMA
        ("AEVHQR", vec![residue(3, 34)]),     // tau vs pi methylhistidine
        ("ADKTNVKAAWG", vec![residue(3, 121)]),
        ("PEPCK", vec![residue(3, 121)]),
        ("AQPEPK", vec![residue(1, 28)]),
        (
            "EPEPK",
            vec![unimod(FoundationModificationSite::NTerm, 0, 28)],
        ),
        (
            "PEPTIDEK",
            vec![unimod(FoundationModificationSite::NTerm, 0, 36)],
        ),
        ("PEPTIDEL", vec![residue(7, 188)]),
        ("PEPTIDER", vec![residue(7, 259)]),
        ("PEPTIDEK", vec![residue(7, 267)]),
        ("PEPTIDEK", vec![residue(7, 34), residue(7, 36)]),
        (
            "QPEPK",
            vec![
                unimod(FoundationModificationSite::NTerm, 0, 28),
                unimod(FoundationModificationSite::NTerm, 0, 1),
            ],
        ),
        (
            "PEPTIDEK",
            vec![FoundationModification::unimod(
                FoundationModificationSite::Residue(7),
                7,
                121,
                0.0,
            )],
        ),
    ];
    for (sequence, modifications) in rejected {
        let error = featurize(sequence, modifications.clone()).unwrap_err();
        assert!(error.contains(sequence), "{error}");
        assert!(
            error.contains("not supported")
                || error.contains("conflicting")
                || error.contains("disagrees"),
            "{sequence} {modifications:?}: {error}"
        );
    }
}

#[test]
fn legacy_unsupported_sites_keep_pseudo_fallback() {
    // Oxidation on W and phospho on S were pseudo nodes before and remain so.
    let batch = featurize("PEWSK", vec![residue(2, 35), residue(3, 21)]).unwrap();
    assert_eq!(pseudo_atoms(&batch), 2);
}
