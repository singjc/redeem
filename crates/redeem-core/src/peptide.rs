//! Peptidoform representation shared by every model, loader, and binding.

use crate::chemistry::{
    common_unimod_definition, exact_graph_modification_at, residue_graph,
    unimod_requires_exact_graph, ExactGraphModification, ModificationAttachmentSite,
    ResidueModificationRequest,
};
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};

/// Chemical scope of a peptide modification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FoundationModificationSite {
    /// Modification is attached to a specific zero-based residue index.
    Residue(usize),
    /// Modification is attached to the peptide N terminus.
    NTerm,
    /// Modification is attached to the peptide C terminus.
    CTerm,
}

/// A site-specific modification supplied to the chemistry featurizer.
///
/// `unimod_id` preserves canonical modification identity when the source table
/// provides it.  `mass_delta` is retained for numerical compatibility and as a
/// fallback for open/unknown mass-shift annotations.
#[derive(Debug, Clone, PartialEq)]
pub struct FoundationModification {
    /// Zero-based residue index used by the current residue-local graph.
    ///
    /// Terminal modifications are provisionally anchored to residue 0 or the
    /// final residue respectively until explicit terminal graph nodes are added.
    pub residue_index: usize,
    /// Monoisotopic mass delta.
    pub mass_delta: f32,
    /// Canonical UniMod accession when known.
    pub unimod_id: Option<u32>,
    /// Chemical site/scope of the modification.
    pub site: FoundationModificationSite,
}

impl FoundationModification {
    /// Construct an unresolved/open mass-shift modification on a residue.
    pub fn mass_delta(residue_index: usize, mass_delta: f32) -> Self {
        Self::mass_delta_at_site(
            FoundationModificationSite::Residue(residue_index),
            residue_index,
            mass_delta,
        )
    }

    /// Construct an unresolved/open mass-shift modification at an explicit
    /// residue or terminal site.
    pub fn mass_delta_at_site(
        site: FoundationModificationSite,
        residue_index: usize,
        mass_delta: f32,
    ) -> Self {
        Self {
            residue_index,
            mass_delta,
            unimod_id: None,
            site,
        }
    }

    /// Construct a canonical UniMod modification.
    pub fn unimod(
        site: FoundationModificationSite,
        residue_index: usize,
        unimod_id: u32,
        mass_delta: f32,
    ) -> Self {
        Self {
            residue_index,
            mass_delta,
            unimod_id: Some(unimod_id),
            site,
        }
    }

    /// Residue-local chemistry request for this modification.
    pub fn residue_request(&self) -> ResidueModificationRequest {
        ResidueModificationRequest {
            unimod_id: self.unimod_id,
            site: match self.site {
                FoundationModificationSite::Residue(_) => ModificationAttachmentSite::Residue,
                FoundationModificationSite::NTerm => ModificationAttachmentSite::NTerm,
                FoundationModificationSite::CTerm => ModificationAttachmentSite::CTerm,
            },
            residue_index: self.residue_index,
            mass_delta: self.mass_delta,
        }
    }

    /// Stable human-readable identity used by reports and split keys.
    pub fn identity_label(&self) -> String {
        match self.unimod_id {
            Some(id) => format!("UniMod:{id}"),
            None => format!("Mass:{:+.4}", self.mass_delta),
        }
    }
}

/// Resolve the exact local graph transformation for one canonical modification.
///
/// Returning `None` is intentional: unsupported UniMod/site combinations and
/// open mass shifts retain the generic pseudo-mass representation.
pub fn exact_graph_modification_for(
    residue: char,
    modification: &FoundationModification,
) -> Option<ExactGraphModification> {
    let request = modification.residue_request();
    exact_graph_modification_at(
        request.unimod_id?,
        residue,
        request.site,
        request.residue_index,
    )
}

/// Input peptidoform consumed by the foundation featurizer.
#[derive(Debug, Clone, PartialEq)]
pub struct PeptidoformInput {
    /// Unmodified amino-acid sequence.
    pub sequence: String,
    /// Site-specific modifications.
    pub modifications: Vec<FoundationModification>,
}

impl PeptidoformInput {
    /// Construct an unmodified peptidoform.
    pub fn unmodified(sequence: impl Into<String>) -> Self {
        Self {
            sequence: sequence.into(),
            modifications: Vec::new(),
        }
    }
}

/// Parse a peptide carrying numeric mass-shift annotations into the foundation
/// peptidoform representation.
///
/// Supported forms include `M[+15.9949]`, `C(+57.0215)`, and common
/// `UniMod:<id>` annotations.  Flanking-residue notation such as
/// `K.PEPTIDE.R` is also accepted.  Unknown named modifications return an
/// explicit error rather than silently becoming zero-mass modifications.
pub fn parse_modified_peptide(raw: &str) -> Result<PeptidoformInput> {
    let raw = strip_flanking_residues(raw.trim());
    // Some OpenSWATH exports use a terminal sentinel dot before an N-terminal
    // modification, e.g. `.(UniMod:1)PEPTIDE`.  It is not a residue/flanking
    // amino acid and should not make an otherwise valid peptidoform fail.
    let raw = raw.trim_matches('.');
    let chars: Vec<char> = raw.chars().collect();
    let mut sequence = String::new();
    let mut modifications = Vec::new();
    let mut index = 0usize;
    let mut last_residue = None::<usize>;

    while index < chars.len() {
        let ch = chars[index];
        if ch.is_ascii_alphabetic() {
            let residue = ch.to_ascii_uppercase();
            if !"ACDEFGHIKLMNPQRSTVWY".contains(residue) {
                return Err(anyhow!("unsupported residue '{ch}' in '{raw}'"));
            }
            sequence.push(residue);
            last_residue = Some(sequence.len() - 1);
            index += 1;
            continue;
        }
        if ch == '[' || ch == '(' {
            let closing = if ch == '[' { ']' } else { ')' };
            let start = index + 1;
            let mut end = start;
            while end < chars.len() && chars[end] != closing {
                end += 1;
            }
            if end >= chars.len() {
                return Err(anyhow!("unterminated modification in '{raw}'"));
            }
            let token: String = chars[start..end].iter().collect();
            let parsed = parse_modification_annotation(&token)?;
            let (site, residue_index) = match last_residue {
                Some(residue_index) => (
                    FoundationModificationSite::Residue(residue_index),
                    residue_index,
                ),
                None => (FoundationModificationSite::NTerm, 0),
            };
            let modification = match parsed.unimod_id {
                Some(unimod_id) => FoundationModification::unimod(
                    site,
                    residue_index,
                    unimod_id,
                    parsed.mass_delta,
                ),
                None => FoundationModification::mass_delta_at_site(
                    site,
                    residue_index,
                    parsed.mass_delta,
                ),
            };
            modifications.push(modification);
            index = end + 1;
            continue;
        }
        if ch == '_' || ch == '-' || ch.is_whitespace() {
            index += 1;
            continue;
        }
        return Err(anyhow!("unexpected character '{ch}' in peptide '{raw}'"));
    }

    if sequence.is_empty() {
        return Err(anyhow!("peptide '{raw}' contains no amino acids"));
    }
    let peptide = PeptidoformInput {
        sequence,
        modifications: canonicalize_exact_only_sites(modifications),
    };
    validate_exact_only_chemistry(&peptide).with_context(|| format!("peptide '{raw}'"))?;
    Ok(peptide)
}

/// Gln->pyro-Glu (UniMod:28, position "Any N-term") is canonically an N-terminal
/// modification; `Q[UniMod:28]...` and `[UniMod:28]-Q...` load identically.
fn canonicalize_exact_only_sites(
    mut modifications: Vec<FoundationModification>,
) -> Vec<FoundationModification> {
    for modification in &mut modifications {
        if modification.unimod_id == Some(28)
            && modification.site == FoundationModificationSite::Residue(0)
        {
            modification.site = FoundationModificationSite::NTerm;
        }
    }
    modifications
}

/// Reject, at load time, exact-only accessions on unsupported or ambiguous
/// sites (e.g. methyl-/dimethyl-arginine) and conflicting combinations, using
/// the same chemistry the featurizer applies. Peptides carrying only legacy or
/// open mass-shift modifications are not inspected.
fn validate_exact_only_chemistry(peptide: &PeptidoformInput) -> Result<()> {
    let exact_only =
        |m: &FoundationModification| m.unimod_id.is_some_and(unimod_requires_exact_graph);
    if !peptide.modifications.iter().any(exact_only) {
        return Ok(());
    }
    for (index, residue) in peptide.sequence.chars().enumerate() {
        let requests: Vec<_> = peptide
            .modifications
            .iter()
            .filter(|m| m.residue_index == index)
            .map(FoundationModification::residue_request)
            .collect();
        if !requests
            .iter()
            .any(|r| r.unimod_id.is_some_and(unimod_requires_exact_graph))
        {
            continue;
        }
        let mut graph =
            residue_graph(residue).ok_or_else(|| anyhow!("unsupported residue '{residue}'"))?;
        graph
            .apply_modifications(&requests)
            .map_err(|error| anyhow!(error))?;
    }
    Ok(())
}

fn strip_flanking_residues(raw: &str) -> &str {
    let mut dots = raw.match_indices('.');
    let first = dots.next().map(|(index, _)| index);
    let second = dots.next().map(|(index, _)| index);
    if let (Some(first), Some(second)) = (first, second) {
        if first <= 2 && second > first + 1 && second + 1 < raw.len() {
            return &raw[first + 1..second];
        }
    }
    raw
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ParsedModificationAnnotation {
    mass_delta: f32,
    unimod_id: Option<u32>,
}

fn parse_modification_annotation(token: &str) -> Result<ParsedModificationAnnotation> {
    let normalized = token.trim().trim_start_matches('+').replace(' ', "");
    if let Ok(value) = normalized.parse::<f32>() {
        return Ok(ParsedModificationAnnotation {
            mass_delta: value,
            unimod_id: None,
        });
    }
    let lowercase = normalized.to_ascii_lowercase();
    if let Some(id) = lowercase
        .strip_prefix("unimod:")
        .and_then(|value| value.parse::<u32>().ok())
    {
        let definition = common_unimod_definition(id).ok_or_else(|| {
            anyhow!("UniMod:{id} is not in the built-in foundation modification registry")
        })?;
        return Ok(ParsedModificationAnnotation {
            mass_delta: definition.mass_delta,
            unimod_id: Some(id),
        });
    }
    Err(anyhow!(
        "unsupported modification annotation '{token}'; provide a numeric mass delta or supported UniMod id"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_numeric_and_unimod_modifications() {
        let peptide = parse_modified_peptide("SKEEET[+79.9663]SIDM(UniMod:35)K").unwrap();
        assert_eq!(peptide.sequence, "SKEEETSIDMK");
        assert_eq!(peptide.modifications.len(), 2);
        assert_eq!(peptide.modifications[0].residue_index, 5);
        assert_eq!(peptide.modifications[0].unimod_id, None);
        assert_eq!(
            peptide.modifications[0].site,
            FoundationModificationSite::Residue(5)
        );
        assert!((peptide.modifications[0].mass_delta - 79.9663).abs() < 1e-4);
        assert_eq!(peptide.modifications[1].unimod_id, Some(35));
        assert_eq!(
            peptide.modifications[1].site,
            FoundationModificationSite::Residue(9)
        );
        assert!((peptide.modifications[1].mass_delta - 15.994915).abs() < 1e-5);
    }

    #[test]
    fn parses_openswath_terminal_sentinel_modification() {
        let peptide = parse_modified_peptide(".(UniMod:1)AAAAAAGAASGLPGPVAQGLK").unwrap();
        assert_eq!(peptide.sequence, "AAAAAAGAASGLPGPVAQGLK");
        assert_eq!(peptide.modifications.len(), 1);
        assert_eq!(peptide.modifications[0].residue_index, 0);
        assert_eq!(peptide.modifications[0].unimod_id, Some(1));
        assert_eq!(
            peptide.modifications[0].site,
            FoundationModificationSite::NTerm
        );
        assert!((peptide.modifications[0].mass_delta - 42.010565).abs() < 1e-5);
    }

    #[test]
    fn parses_exact_corpus_unimod_annotations_in_corpus_notation() {
        let cases = [
            (
                "AAVVK[UNIMOD:121]FHPIQGHR",
                121,
                FoundationModificationSite::Residue(4),
            ),
            (
                "AAAGAGSAALK[UNIMOD:34]",
                34,
                FoundationModificationSite::Residue(10),
            ),
            (
                "AAGE[UNIMOD:34]QVSNM",
                34,
                FoundationModificationSite::Residue(3),
            ),
            (
                "AEVSDVGNAILDGAK[UNIMOD:36]",
                36,
                FoundationModificationSite::Residue(14),
            ),
            (
                "AEVK[UNIMOD:37]QR",
                37,
                FoundationModificationSite::Residue(3),
            ),
            (
                "AAAAAAALQAK[UNIMOD:259]",
                259,
                FoundationModificationSite::Residue(10),
            ),
            (
                "AAAAAAAAGAFAGR[UNIMOD:267]",
                267,
                FoundationModificationSite::Residue(13),
            ),
            (
                "PEPTIDEK[UNIMOD:188]",
                188,
                FoundationModificationSite::Residue(7),
            ),
            (
                "[UNIMOD:28]QPEPTIDEK",
                28,
                FoundationModificationSite::NTerm,
            ),
            (
                "[UNIMOD:28]-QPEPTIDEK",
                28,
                FoundationModificationSite::NTerm,
            ),
            (
                "Q[UNIMOD:28]PEPTIDEK",
                28,
                FoundationModificationSite::NTerm,
            ),
            (
                ".(UniMod:28)QPEPTIDEK",
                28,
                FoundationModificationSite::NTerm,
            ),
        ];
        for (raw, id, site) in cases {
            let peptide = parse_modified_peptide(raw).unwrap_or_else(|e| panic!("{raw}: {e:#}"));
            assert_eq!(peptide.modifications.len(), 1, "{raw}");
            let modification = &peptide.modifications[0];
            assert_eq!(modification.unimod_id, Some(id), "{raw}");
            assert_eq!(modification.site, site, "{raw}");
            assert_eq!(
                modification.mass_delta,
                common_unimod_definition(id).unwrap().mass_delta,
                "{raw}"
            );
            let residue = peptide
                .sequence
                .chars()
                .nth(modification.residue_index)
                .unwrap();
            assert!(
                exact_graph_modification_for(residue, modification).is_some(),
                "{raw}"
            );
        }
        // Stacked label + structural PTM on one lysine is preserved in order.
        let stacked =
            parse_modified_peptide("LGGK[UNIMOD:259][UNIMOD:121]AAR[UNIMOD:267]").unwrap();
        let ids: Vec<_> = stacked.modifications.iter().map(|m| m.unimod_id).collect();
        assert_eq!(ids, [Some(259), Some(121), Some(267)]);
    }

    #[test]
    fn rejects_ambiguous_or_unsupported_exact_corpus_sites_at_load() {
        for raw in [
            "ATER[UNIMOD:36]RELLEK",   // ADMA vs SDMA
            "ATERR[UNIMOD:34]ELLEK",   // omega vs delta monomethylarginine
            "AEVH[UNIMOD:34]QR",       // tau vs pi methylhistidine
            "ADKT[UNIMOD:121]NVKAAWG", // non-canonical O-linked Gly-Gly
            "AQ[UNIMOD:28]PEPK",       // pyro-Glu requires the N-terminal Q
            "[UNIMOD:28]EPEPK",
            "[UNIMOD:36]-PEPTIDEK",
            "PEPTIDEL[UNIMOD:188]",
            "PEPTIDER[UNIMOD:259]",
            "PEPTIDEK[UNIMOD:267]",
            "PEPTIDEK[UNIMOD:34][UNIMOD:36]",
            "PEPTIDEK[UNIMOD:1][UNIMOD:121]",
            "K[UNIMOD:121][UNIMOD:2016]AA",
            "K[UNIMOD:2016][UNIMOD:121]AA",
            "K[UNIMOD:121][UNIMOD:737]AA",
            "[UNIMOD:1][UNIMOD:28]QPEPK",
        ] {
            let error = format!("{:#}", parse_modified_peptide(raw).unwrap_err());
            assert!(error.contains(raw), "{raw}: {error}");
            assert!(
                error.contains("not supported") || error.contains("conflicting"),
                "{raw}: {error}"
            );
        }
        // A terminal label and a side-chain remnant occupy distinct amines.
        assert!(parse_modified_peptide("[UNIMOD:2016]-K[UNIMOD:121]AA").is_ok());
        assert!(parse_modified_peptide("[UNIMOD:737]-K[UNIMOD:121]AA").is_ok());
        // Legacy behavior is unchanged: oxidation on W still loads (pseudo fallback).
        assert!(parse_modified_peptide("PEW[UNIMOD:35]K").is_ok());
    }
}
