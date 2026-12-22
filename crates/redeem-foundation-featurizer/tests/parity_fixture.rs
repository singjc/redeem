use redeem_foundation_featurizer::{
    FoundationFeaturizerConfig, FoundationModification, FoundationModificationSite,
    FoundationTensorBatch, PeptideGraphFeaturizer, PeptidoformInput,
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
        // Training semantics: instrument id 0 is the learned unknown category.
        assert_eq!(
            batch.instrument_present[0],
            f32::from(u8::from(batch.instrument_ids[0] > 0)),
            "{}: instrument_present must equal (instrument_id > 0)",
            fields[0]
        );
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

const GOLDEN_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/golden_tensors.tsv");

fn fixture_batch(featurizer: &PeptideGraphFeaturizer, fields: &[&str]) -> FoundationTensorBatch {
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
    batch
}

/// Sparse golden dump: one `case_id\ttensor\tsize\tindex=value,...` line per tensor.
/// Only non-zero flat indices are listed; `size` is the full flat length.
fn golden_dump() -> String {
    let featurizer = PeptideGraphFeaturizer::new(FoundationFeaturizerConfig {
        max_sequence_len: 64,
        max_atoms_per_residue: 24,
        atom_feature_dim: 12,
    })
    .unwrap();
    let mut out = String::from("case_id\ttensor\tsize\tnonzero_index_value_pairs\n");
    for row in CASES.lines().skip(1) {
        let fields: Vec<_> = row.split('\t').collect();
        let b = fixture_batch(&featurizer, &fields);
        let floats: [(&str, &Vec<f32>); 11] = [
            ("atom_features", &b.atom_features),
            ("adjacency", &b.adjacency),
            ("atom_mask", &b.atom_mask),
            ("residue_mask", &b.residue_mask),
            ("charge", &b.charge),
            ("charge_present", &b.charge_present),
            ("precursor_mz", &b.precursor_mz),
            ("precursor_mz_present", &b.precursor_mz_present),
            ("nce", &b.nce),
            ("nce_present", &b.nce_present),
            ("instrument_present", &b.instrument_present),
        ];
        let mut line = |name: &str, vals: Vec<String>, size: usize| {
            out.push_str(&format!(
                "{}\t{}\t{}\t{}\n",
                fields[0],
                name,
                size,
                vals.join(",")
            ));
        };
        for (name, v) in [
            ("residue_ids", &b.residue_ids),
            ("instrument_ids", &b.instrument_ids),
        ] {
            let nz = v
                .iter()
                .enumerate()
                .filter(|(_, x)| **x != 0)
                .map(|(i, x)| format!("{i}={x}"))
                .collect();
            line(name, nz, v.len());
        }
        for (name, v) in floats {
            let nz = v
                .iter()
                .enumerate()
                .filter(|(_, x)| **x != 0.0)
                .map(|(i, x)| format!("{i}={x:e}"))
                .collect();
            line(name, nz, v.len());
        }
    }
    out
}

/// Regenerate with `REDEEM_BLESS_GOLDEN=1 cargo test -p redeem-foundation-featurizer`.
#[test]
fn foundation_v3_fixture_golden_tensors_are_stable() {
    let dump = golden_dump();
    if std::env::var_os("REDEEM_BLESS_GOLDEN").is_some() {
        std::fs::write(GOLDEN_PATH, &dump).unwrap();
    }
    let golden = std::fs::read_to_string(GOLDEN_PATH)
        .expect("missing golden; run with REDEEM_BLESS_GOLDEN=1");
    assert!(
        golden == dump,
        "golden tensors drifted; rerun with REDEEM_BLESS_GOLDEN=1 and review"
    );
}
