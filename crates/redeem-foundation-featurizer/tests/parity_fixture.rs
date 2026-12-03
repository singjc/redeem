use redeem_foundation_featurizer::{
    FoundationFeaturizerConfig, FoundationModification, FoundationModificationSite,
    PeptideGraphFeaturizer, PeptidoformInput,
};

const CASES: &str = include_str!("../fixtures/cases.tsv");

fn parse_modification(encoded: &str) -> FoundationModification {
    let fields: Vec<_> = encoded.split(':').collect();
    match fields.as_slice() {
        ["N-term", "UniMod", unimod_id, mass_delta] => FoundationModification::unimod(
            FoundationModificationSite::NTerm,
            0,
            unimod_id.parse().unwrap(),
            mass_delta.parse().unwrap(),
        ),
        [index, "UniMod", unimod_id, mass_delta] => FoundationModification::unimod(
            FoundationModificationSite::Residue(index.parse().unwrap()),
            index.parse().unwrap(),
            unimod_id.parse().unwrap(),
            mass_delta.parse().unwrap(),
        ),
        ["C-term", "mass", mass_delta] => FoundationModification::mass_delta_at_site(
            FoundationModificationSite::CTerm,
            0,
            mass_delta.parse().unwrap(),
        ),
        [index, "mass", mass_delta] => {
            FoundationModification::mass_delta(index.parse().unwrap(), mass_delta.parse().unwrap())
        }
        _ => panic!("invalid fixture modification: {encoded}"),
    }
}

#[test]
fn foundation_v3_fixture_cases_preserve_the_shared_contract() {
    let mut rows = CASES.lines();
    let header = rows.next().unwrap();
    assert_eq!(
        header,
        "case_id\tsequence\tmodifications\tcharge\tcharge_present\tprecursor_mz\tprecursor_mz_present\tnce\tnce_present\tinstrument_id\tinstrument_present"
    );

    let config = FoundationFeaturizerConfig {
        max_sequence_len: 64,
        max_atoms_per_residue: 24,
        atom_feature_dim: 12,
    };
    let featurizer = PeptideGraphFeaturizer::new(config).unwrap();
    let mut seen = 0;

    for row in rows {
        let fields: Vec<_> = row.split('\t').collect();
        assert_eq!(fields.len(), 11, "fixture row: {row}");
        let modifications = if fields[2].is_empty() {
            Vec::new()
        } else {
            fields[2].split(';').map(parse_modification).collect()
        };
        let peptide = PeptidoformInput {
            sequence: fields[1].to_owned(),
            modifications,
        };
        let mut batch = featurizer.featurize_data(&[peptide]).unwrap();
        batch.charge[0] = fields[3].parse().unwrap();
        batch.charge_present[0] = fields[4].parse().unwrap();
        batch.precursor_mz[0] = fields[5].parse().unwrap();
        batch.precursor_mz_present[0] = fields[6].parse().unwrap();
        batch.nce[0] = fields[7].parse().unwrap();
        batch.nce_present[0] = fields[8].parse().unwrap();
        batch.instrument_ids[0] = fields[9].parse().unwrap();
        batch.instrument_present[0] = fields[10].parse().unwrap();
        batch.validate().unwrap();
        assert_eq!(batch.max_sequence_len, 64);
        assert_eq!(batch.max_atoms_per_residue, 24);
        assert_eq!(batch.atom_feature_dim, 12);
        if fields[0] == "open_mass_and_unknown_context" {
            assert_eq!(batch.charge_present, [0.0]);
            assert_eq!(batch.precursor_mz_present, [0.0]);
            assert_eq!(batch.nce_present, [0.0]);
            assert_eq!(batch.instrument_present, [0.0]);
        }
        seen += 1;
    }

    assert_eq!(seen, 4);
}
