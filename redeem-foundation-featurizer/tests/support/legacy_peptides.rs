// Shared legacy-parity corpus, `include!`d by the slim featurizer and redeem-properties
// tests. Callers must have `Modification`, `ModificationSite`, and
// `Peptidoform` in scope (both crates expose identical constructors).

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
fn legacy_peptides() -> Vec<Peptidoform> {
    let mut peptides = vec![Peptidoform::unmodified(RESIDUES)];
    for residue in RESIDUES.chars() {
        let sequence = format!("G{residue}A");
        peptides.push(Peptidoform::unmodified(sequence.clone()));
        for (id, mass) in LEGACY_UNIMOD {
            peptides.push(Peptidoform {
                sequence: sequence.clone(),
                modifications: vec![Modification::unimod(
                    ModificationSite::Residue(1),
                    1,
                    id,
                    mass,
                )],
            });
            let terminal = format!("{residue}GA");
            peptides.push(Peptidoform {
                sequence: terminal.clone(),
                modifications: vec![Modification::unimod(
                    ModificationSite::NTerm,
                    0,
                    id,
                    mass,
                )],
            });
            let c_terminal = format!("GA{residue}");
            peptides.push(Peptidoform {
                sequence: c_terminal,
                modifications: vec![Modification::unimod(
                    ModificationSite::CTerm,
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
            peptides.push(Peptidoform {
                sequence: sequence.clone(),
                modifications: vec![Modification::mass_delta(1, mass)],
            });
        }
    }
    peptides.push(Peptidoform {
        sequence: "KCMNQK".into(),
        modifications: vec![
            Modification::unimod(ModificationSite::NTerm, 0, 1, 42.010_565),
            Modification::unimod(
                ModificationSite::Residue(0),
                0,
                1,
                42.010_565,
            ),
            Modification::unimod(
                ModificationSite::Residue(1),
                1,
                4,
                57.021_465,
            ),
            Modification::unimod(
                ModificationSite::Residue(2),
                2,
                35,
                15.994_915,
            ),
            Modification::mass_delta(2, 1.0),
            Modification::unimod(ModificationSite::Residue(3), 3, 7, 0.984_016),
            Modification::unimod(ModificationSite::Residue(4), 4, 7, 0.984_016),
            Modification::unimod(
                ModificationSite::Residue(5),
                5,
                737,
                229.162_93,
            ),
            Modification::mass_delta_at_site(
                ModificationSite::CTerm,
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
