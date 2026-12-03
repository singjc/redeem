//! Andes-to-Foundation input adapters.
//!
//! Andes owns its domain `Form` representation. This module deliberately keeps
//! that dependency at the boundary: callers provide the normal peptide/form
//! fields and receive the canonical Foundation peptidoform plus context. No
//! chemistry is reimplemented here.

use super::{parse_modified_peptide, PeptidoformInput, TrainingContext};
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

impl AndesPeptideForm {
    /// Convert a normal Andes peptide form at the canonical boundary.
    pub fn into_foundation(self) -> Result<(PeptidoformInput, TrainingContext)> {
        let raw = self
            .sequence
            .as_deref()
            .or(self.modified_sequence.as_deref())
            .map(str::trim)
            .filter(|value| !value.is_empty())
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
    fn missing_form_fails_closed() {
        let error = AndesPeptideForm::default().into_foundation().unwrap_err();
        assert!(error.to_string().contains("no peptide sequence"));
    }
}
