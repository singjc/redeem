//! Monoisotopic masses, peptide/precursor mass arithmetic, and CCS <-> ion
//! mobility conversion.

use crate::peptide::PeptidoformInput;

pub const PROTON_MASS_DA: f64 = 1.007_276_466_77;
pub const WATER_MASS_DA: f64 = 18.010_564_684;
pub const AMMONIA_MASS_DA: f64 = 17.026_549_101;

/// Monoisotopic neutral mass of one canonical amino-acid residue (free amino acid minus H2O).
pub fn residue_mass(residue: char) -> Option<f64> {
    Some(match residue {
        'A' => 71.037_113_805,
        'C' => 103.009_184_505,
        'D' => 115.026_943_065,
        'E' => 129.042_593_135,
        'F' => 147.068_413_945,
        'G' => 57.021_463_735,
        'H' => 137.058_911_875,
        'I' | 'L' => 113.084_063_975,
        'K' => 128.094_963_015,
        'M' => 131.040_484_645,
        'N' => 114.042_927_470,
        'P' => 97.052_763_875,
        'Q' => 128.058_577_540,
        'R' => 156.101_111_050,
        'S' => 87.032_028_435,
        'T' => 101.047_678_505,
        'V' => 99.068_413_945,
        'W' => 186.079_312_980,
        'Y' => 163.063_328_575,
        _ => return None,
    })
}

/// Neutral peptide mass including water and all modification deltas.
pub fn peptidoform_neutral_mass(peptide: &PeptidoformInput) -> Result<f64, String> {
    let mut mass = WATER_MASS_DA;
    for residue in peptide.sequence.chars() {
        mass += residue_mass(residue)
            .ok_or_else(|| format!("unsupported residue '{residue}' for peptide mass"))?;
    }
    for modification in &peptide.modifications {
        if !modification.mass_delta.is_finite() {
            return Err(format!(
                "non-finite modification mass for {}",
                modification.identity_label()
            ));
        }
        mass += modification.mass_delta as f64;
    }
    Ok(mass)
}

/// Theoretical precursor m/z of a peptidoform at a positive charge.
pub fn precursor_mz(peptide: &PeptidoformInput, charge: i32) -> Result<f64, String> {
    if charge <= 0 {
        return Err(format!("precursor charge must be positive, got {charge}"));
    }
    let z = f64::from(charge);
    Ok((peptidoform_neutral_mass(peptide)? + z * PROTON_MASS_DA) / z)
}

/// Convert measured precursor m/z and positive charge into neutral mass.
pub fn precursor_neutral_mass(precursor_mz: f64, charge: i32) -> Result<f64, String> {
    if !(precursor_mz > 0.0 && precursor_mz.is_finite()) || charge <= 0 {
        return Err("precursor m/z must be finite/positive and charge must be positive".into());
    }
    Ok(precursor_mz * charge as f64 - PROTON_MASS_DA * charge as f64)
}

/// Signed candidate-minus-observed neutral precursor mass error in Da.
pub fn precursor_mass_error_da(
    peptide: &PeptidoformInput,
    precursor_mz: f64,
    charge: i32,
) -> Result<f64, String> {
    Ok(peptidoform_neutral_mass(peptide)? - precursor_neutral_mass(precursor_mz, charge)?)
}

/// Whether a candidate satisfies a hard precursor neutral-mass tolerance.
pub fn precursor_mass_consistent(
    peptide: &PeptidoformInput,
    precursor_mz: f64,
    charge: i32,
    tolerance_da: f64,
) -> Result<bool, String> {
    if !(tolerance_da > 0.0 && tolerance_da.is_finite()) {
        return Err("precursor mass tolerance must be positive and finite".into());
    }
    Ok(precursor_mass_error_da(peptide, precursor_mz, charge)?.abs() <= tolerance_da)
}

// ponytail: N2 drift gas and AlphaPeptDeep's coefficient are hard-coded; make them
// parameters if non-Bruker/non-N2 instruments are ever supported.
const IM_GAS_MASS: f64 = 28.0;
const CCS_IM_COEF: f64 = 1059.62245;

/// Reduced mass of the ion/drift-gas pair used by the Mason-Schamp conversion.
pub fn reduced_mass(precursor_mz: f64, charge: f64) -> f64 {
    let ion_mass = precursor_mz * charge;
    ion_mass * IM_GAS_MASS / (ion_mass + IM_GAS_MASS)
}

/// CCS (A^2) to 1/K0 for Bruker timsTOF instruments.
pub fn ccs_to_mobility_bruker(ccs: f64, charge: f64, precursor_mz: f64) -> f64 {
    ccs * reduced_mass(precursor_mz, charge).sqrt() / (charge * CCS_IM_COEF)
}

/// 1/K0 to CCS (A^2) for Bruker timsTOF instruments.
pub fn ion_mobility_to_ccs_bruker(mobility: f64, charge: i32, precursor_mz: f64) -> f32 {
    let z = charge as f64;
    ((mobility * z * CCS_IM_COEF) / reduced_mass(precursor_mz, z).sqrt()) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ccs_conversions_match_alphapeptdeep_exactly() {
        // Reference values from AlphaPeptDeep (Python), compared bit-for-bit.
        assert_eq!(
            ccs_to_mobility_bruker(0.032652, 2.0, 762.329553),
            8.078969627454307e-05
        );
        assert_eq!(
            ion_mobility_to_ccs_bruker(8.078969627454307e-05, 2, 762.329553),
            0.032652
        );
    }

    #[test]
    fn mobility_round_trips_through_ccs() {
        let ccs = ion_mobility_to_ccs_bruker(0.9, 2, 600.0) as f64;
        assert!((ccs_to_mobility_bruker(ccs, 2.0, 600.0) - 0.9).abs() < 1e-5);
    }

    #[test]
    fn peptide_precursor_mz_matches_reference() {
        // PEPTIDE [M+2H]2+ = 400.6872
        let mz = precursor_mz(&PeptidoformInput::unmodified("PEPTIDE"), 2).unwrap();
        assert!((mz - 400.687_258).abs() < 1e-4, "{mz}");
    }
}
