// Shared legacy-parity corpus, `include!`d by the slim featurizer and redeem-properties
// tests. Callers must have `FoundationModification`, `FoundationModificationSite`, and
// `PeptidoformInput` in scope (both crates expose identical constructors).

const RESIDUES: &str = "ACDEFGHIKLMNPQRSTVWY";
const LEGACY_UNIMOD: [(u32, f32); 7] = [
    (1, 42.010_565),
    (4, 57.021_465),
    (7, 0.984_016),
    (21, 79.966_33),
    (35, 15.994_915),
    (737, 229.162_93),
    (2016, 304.207_15),
];

/// Legacy-accepted inputs: every residue, every legacy UniMod id at every residue,
/// N-terminal and C-terminal site (exact or pseudo fallback), open mass shifts
/// (including masses numerically equal to the new corpus PTMs), and stacked
/// modifications.
#[allow(clippy::excessive_precision)]
fn legacy_peptides() -> Vec<PeptidoformInput> {
    let mut peptides = vec![PeptidoformInput::unmodified(RESIDUES)];
    for residue in RESIDUES.chars() {
        let sequence = format!("G{residue}A");
        peptides.push(PeptidoformInput::unmodified(sequence.clone()));
        for (id, mass) in LEGACY_UNIMOD {
            peptides.push(PeptidoformInput {
                sequence: sequence.clone(),
                modifications: vec![FoundationModification::unimod(
                    FoundationModificationSite::Residue(1),
                    1,
                    id,
                    mass,
                )],
            });
            let terminal = format!("{residue}GA");
            peptides.push(PeptidoformInput {
                sequence: terminal.clone(),
                modifications: vec![FoundationModification::unimod(
                    FoundationModificationSite::NTerm,
                    0,
                    id,
                    mass,
                )],
            });
            let c_terminal = format!("GA{residue}");
            peptides.push(PeptidoformInput {
                sequence: c_terminal,
                modifications: vec![FoundationModification::unimod(
                    FoundationModificationSite::CTerm,
                    2,
                    id,
                    mass,
                )],
            });
        }
        for mass in [
            -17.026_549f32,
            6.020_129,
            8.014_199,
            10.008_269,
            14.015_65,
            28.0313,
            42.046_95,
            114.042_927,
            -500.0,
            500.0,
        ] {
            peptides.push(PeptidoformInput {
                sequence: sequence.clone(),
                modifications: vec![FoundationModification::mass_delta(1, mass)],
            });
        }
    }
    peptides.push(PeptidoformInput {
        sequence: "KCMNQK".into(),
        modifications: vec![
            FoundationModification::unimod(FoundationModificationSite::NTerm, 0, 1, 42.010_565),
            FoundationModification::unimod(
                FoundationModificationSite::Residue(0),
                0,
                1,
                42.010_565,
            ),
            FoundationModification::unimod(
                FoundationModificationSite::Residue(1),
                1,
                4,
                57.021_465,
            ),
            FoundationModification::unimod(
                FoundationModificationSite::Residue(2),
                2,
                35,
                15.994_915,
            ),
            FoundationModification::mass_delta(2, 1.0),
            FoundationModification::unimod(FoundationModificationSite::Residue(3), 3, 7, 0.984_016),
            FoundationModification::unimod(FoundationModificationSite::Residue(4), 4, 7, 0.984_016),
            FoundationModification::unimod(
                FoundationModificationSite::Residue(5),
                5,
                737,
                229.162_93,
            ),
            FoundationModification::mass_delta_at_site(
                FoundationModificationSite::CTerm,
                5,
                -0.984,
            ),
        ],
    });
    peptides
}

#[allow(dead_code)]
fn fnv(hash: &mut u64, bytes: &[u8]) {
    for byte in bytes {
        *hash ^= u64::from(*byte);
        *hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
}
