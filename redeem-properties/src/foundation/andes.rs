//! Andes-to-Foundation input adapters.
//!
//! Andes owns its domain `Form` representation. This module deliberately keeps
//! that dependency at the boundary: callers provide the normal peptide/form
//! fields and receive the canonical Foundation peptidoform plus context. No
//! chemistry is reimplemented here.

use super::{
    parse_modified_peptide, FoundationConfig, FoundationTensorBatch, PeptideGraphFeaturizer,
    PeptidoformInput, TrainingContext,
};
use anyhow::{bail, Context, Result};

/// Normal peptide input emitted by Andes' Form path.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AndesPeptideForm {
    /// Unmodified amino-acid sequence, when Andes has already split the form.
    pub sequence: Option<String>,
    /// ProForma/modified peptide text used when `sequence` is absent.
    pub modified_sequence: Option<String>,
    /// Precursor context carried by the form.
    pub context: TrainingContext,
}

/// Typed failure for a semantic bridge that this checkout does not provide.
#[derive(Debug)]
pub enum AndesFoundationBridgeError {
    FoundationOnnxContractUnavailable,
}

impl std::fmt::Display for AndesFoundationBridgeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::FoundationOnnxContractUnavailable => formatter.write_str(
                "Andes Form tensors are available, but FoundationOnnx prediction is unavailable: the ONNX predictor input/output contract is not implemented in this checkout",
            ),
        }
    }
}

impl std::error::Error for AndesFoundationBridgeError {}

impl AndesPeptideForm {
    /// Convert a normal Andes peptide form at the canonical boundary.
    pub fn into_foundation(self) -> Result<(PeptidoformInput, TrainingContext)> {
        fn nonblank(value: Option<&str>) -> Option<&str> {
            value.map(str::trim).filter(|v| !v.is_empty())
        }
        let raw = nonblank(self.sequence.as_deref())
            .or_else(|| nonblank(self.modified_sequence.as_deref()))
            .ok_or_else(|| anyhow::anyhow!("Andes Form has no peptide sequence"))?;

        let peptidoform = if self
            .sequence
            .as_deref()
            .is_some_and(|sequence| sequence.trim() == raw)
        {
            validate_plain_sequence(raw)?;
            PeptidoformInput::unmodified(raw)
        } else {
            parse_modified_peptide(raw)
                .with_context(|| format!("parse Andes modified peptide Form '{raw}'"))?
        };

        Ok((peptidoform, self.context))
    }

    /// Produce canonical graph tensors and all eight explicit context tensors.
    /// Unknown context remains unknown through presence tensors and is never
    /// replaced with inferred chemistry or acquisition metadata.
    pub fn into_foundation_tensors(
        self,
        config: FoundationConfig,
    ) -> Result<FoundationTensorBatch> {
        let (peptide, context) = self.into_foundation()?;
        let mut batch = PeptideGraphFeaturizer::new(config)?.featurize_data(&[peptide])?;
        batch.charge = vec![context.charge.unwrap_or_default() as f32];
        batch.charge_present = vec![context.charge.is_some() as u8 as f32];
        batch.precursor_mz = vec![context.precursor_mz.unwrap_or_default()];
        batch.precursor_mz_present = vec![context.precursor_mz.is_some() as u8 as f32];
        batch.nce = vec![context.nce.unwrap_or_default()];
        batch.nce_present = vec![context.nce.is_some() as u8 as f32];
        batch.instrument_ids = vec![context.instrument_id.unwrap_or_default()];
        // Matches the training collator: id 0 is the learned unknown category.
        batch.instrument_present =
            vec![context.instrument_id.is_some_and(|id| id > 0) as u8 as f32];
        batch.validate().map_err(anyhow::Error::msg)?;
        Ok(batch)
    }

    /// Explicitly fail closed instead of fabricating an ONNX predictor contract.
    pub fn predict_with_foundation_onnx(
        self,
        _config: FoundationConfig,
    ) -> std::result::Result<(), AndesFoundationBridgeError> {
        Err(AndesFoundationBridgeError::FoundationOnnxContractUnavailable)
    }
}

/// Convert a normal Andes peptide/form string without silently dropping PTMs.
pub fn foundation_peptidoform_from_andes_form(raw: &str) -> Result<PeptidoformInput> {
    let raw = raw.trim();
    if raw.is_empty() {
        bail!("Andes Form peptide is empty")
    }
    parse_modified_peptide(raw).with_context(|| format!("parse Andes peptide Form '{raw}'"))
}

fn validate_plain_sequence(sequence: &str) -> Result<()> {
    if !sequence.chars().all(|residue| residue.is_ascii_uppercase()) {
        bail!("Andes plain peptide contains non-amino-acid form syntax: '{sequence}'")
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_form_preserves_context() {
        let form = AndesPeptideForm {
            sequence: Some("PEPTIDE".into()),
            context: TrainingContext {
                charge: Some(2),
                ..Default::default()
            },
            ..Default::default()
        };
        let (peptide, context) = form.into_foundation().unwrap();
        assert_eq!(peptide, PeptidoformInput::unmodified("PEPTIDE"));
        assert_eq!(context.charge, Some(2));
    }

    #[test]
    fn modified_form_uses_canonical_parser() {
        let peptide = foundation_peptidoform_from_andes_form("PEP[+15.9949]TIDE").unwrap();
        assert_eq!(peptide.sequence, "PEPTIDE");
        assert_eq!(peptide.modifications.len(), 1);
    }

    #[test]
    fn blank_sequence_falls_back_to_modified_sequence() {
        let form = AndesPeptideForm {
            sequence: Some("  ".into()),
            modified_sequence: Some("PEP[+15.9949]TIDE".into()),
            ..Default::default()
        };
        let (peptide, _) = form.into_foundation().unwrap();
        assert_eq!(peptide.sequence, "PEPTIDE");
        assert_eq!(peptide.modifications.len(), 1);
    }

    #[test]
    fn missing_form_fails_closed() {
        let error = AndesPeptideForm::default().into_foundation().unwrap_err();
        assert!(error.to_string().contains("no peptide sequence"));
    }

    #[test]
    fn tensor_bridge_preserves_unknown_context_without_fabrication() {
        let config = FoundationConfig::default();
        let batch = AndesPeptideForm {
            sequence: Some("PEPTIDE".into()),
            ..Default::default()
        }
        .into_foundation_tensors(config)
        .unwrap();
        assert_eq!(
            batch.atom_features.len(),
            batch.max_sequence_len * batch.max_atoms_per_residue * batch.atom_feature_dim
        );
        assert_eq!(batch.charge, vec![0.0]);
        assert_eq!(batch.charge_present, vec![0.0]);
        assert_eq!(batch.precursor_mz_present, vec![0.0]);
        assert_eq!(batch.nce_present, vec![0.0]);
        assert_eq!(batch.instrument_present, vec![0.0]);
    }

    #[test]
    fn instrument_id_zero_is_the_unknown_category() {
        let form = |instrument_id| AndesPeptideForm {
            sequence: Some("PEPTIDE".into()),
            context: TrainingContext {
                instrument_id,
                ..Default::default()
            },
            ..Default::default()
        };
        let config = FoundationConfig::default();
        let unknown = form(Some(0))
            .into_foundation_tensors(config.clone())
            .unwrap();
        assert_eq!(unknown.instrument_ids, vec![0]);
        assert_eq!(unknown.instrument_present, vec![0.0]);
        let known = form(Some(2)).into_foundation_tensors(config).unwrap();
        assert_eq!(known.instrument_ids, vec![2]);
        assert_eq!(known.instrument_present, vec![1.0]);
    }

    #[test]
    fn onnx_prediction_fails_closed_when_contract_is_missing() {
        let error = AndesPeptideForm::default()
            .predict_with_foundation_onnx(FoundationConfig::default())
            .unwrap_err();
        assert!(error
            .to_string()
            .contains("ONNX predictor input/output contract"));
    }
}
