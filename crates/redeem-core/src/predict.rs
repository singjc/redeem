//! Model-agnostic multi-property prediction API shared by all predictors.

use crate::peptide::{FoundationModification, FoundationModificationSite, PeptidoformInput};
use anyhow::{bail, Result};

/// One site-specific modification in a prediction request. Unlike
/// [`FoundationModification`], terminal sites carry no residue anchor; it is
/// derived from the sequence when the request is resolved.
#[derive(Debug, Clone, PartialEq)]
pub struct PredictionModification {
    pub site: FoundationModificationSite,
    pub mass_delta: f32,
    pub unimod_id: Option<u32>,
}

/// Model-agnostic peptide request used by production predictors.
///
/// Acquisition context is optional so RT-only callers do not need to fabricate
/// charge/NCE/instrument values. Models that need a field treat `None` as unknown.
#[derive(Debug, Clone, PartialEq)]
pub struct PredictionInput {
    pub sequence: String,
    pub modifications: Vec<PredictionModification>,
    pub charge: Option<i32>,
    pub precursor_mz: Option<f32>,
    pub nce: Option<f32>,
    pub instrument_id: Option<u32>,
    pub instrument_name: Option<String>,
}

impl PredictionInput {
    pub fn unmodified(sequence: impl Into<String>) -> Self {
        Self {
            sequence: sequence.into(),
            modifications: Vec::new(),
            charge: None,
            precursor_mz: None,
            nce: None,
            instrument_id: None,
            instrument_name: None,
        }
    }

    /// Resolve the request's sequence and modifications into a peptidoform.
    pub fn peptidoform(&self) -> Result<PeptidoformInput> {
        let peptide_len = self.sequence.chars().count();
        let modifications = self
            .modifications
            .iter()
            .map(|modification| {
                let residue_index = match modification.site {
                    FoundationModificationSite::Residue(index) if index < peptide_len => index,
                    FoundationModificationSite::Residue(index) => bail!(
                        "prediction modification residue index {index} is outside peptide length {peptide_len}"
                    ),
                    FoundationModificationSite::NTerm => 0,
                    FoundationModificationSite::CTerm => peptide_len.saturating_sub(1),
                };
                Ok(match modification.unimod_id {
                    Some(unimod_id) => FoundationModification::unimod(
                        modification.site,
                        residue_index,
                        unimod_id,
                        modification.mass_delta,
                    ),
                    None => FoundationModification::mass_delta_at_site(
                        modification.site,
                        residue_index,
                        modification.mass_delta,
                    ),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(PeptidoformInput {
            sequence: self.sequence.clone(),
            modifications,
        })
    }
}

/// Multi-property prediction for one peptide request.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PredictionOutput {
    pub rt: Option<f32>,
    pub ccs: Option<f32>,
    /// Fragment intensities indexed as `[cleavage][channel]`.
    pub ms2: Option<Vec<Vec<f32>>>,
}

/// Small inference contract shared by prediction backends.
pub trait PredictionModel {
    fn predict_batch(&self, inputs: &[PredictionInput]) -> Result<Vec<PredictionOutput>>;
}
