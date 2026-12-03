//! Conversion of peptide sequences into batched hierarchical molecular graphs.

use super::chemistry::{
    ATOM_FEATURE_DIM, ExactGraphModification, ModificationAttachmentSite, exact_graph_modification,
    residue_graph,
};
use crate::FoundationFeaturizerConfig;
use candle_core::{DType, Device, Result, Tensor};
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
    let unimod_id = modification.unimod_id?;
    let site = match modification.site {
        FoundationModificationSite::Residue(_) => ModificationAttachmentSite::Residue,
        FoundationModificationSite::NTerm => ModificationAttachmentSite::NTerm,
        FoundationModificationSite::CTerm => ModificationAttachmentSite::CTerm,
    };
    exact_graph_modification(unimod_id, residue, site)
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

/// CPU-owned, explicitly typed Foundation input tensors for language-neutral adapters.
///
/// Integer model inputs are represented as `u32` because the production Foundation
/// artifacts consume ONNX `UINT32` for residue and instrument ids.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoundationTensorBatch {
    pub batch_size: usize,
    pub max_sequence_len: usize,
    pub max_atoms_per_residue: usize,
    pub atom_feature_dim: usize,
    pub atom_features: Vec<f32>,
    pub adjacency: Vec<f32>,
    pub atom_mask: Vec<f32>,
    pub residue_ids: Vec<u32>,
    pub residue_mask: Vec<f32>,
    pub instrument_ids: Vec<u32>,
    pub charge: Vec<f32>,
    pub charge_present: Vec<f32>,
    pub precursor_mz: Vec<f32>,
    pub precursor_mz_present: Vec<f32>,
    pub nce: Vec<f32>,
    pub nce_present: Vec<f32>,
    pub instrument_present: Vec<f32>,
}

impl FoundationTensorBatch {
    pub fn validate(&self) -> Result<()> {
        let product = |name: &str, factors: &[usize]| {
            factors.iter().try_fold(1usize, |value, factor| {
                value.checked_mul(*factor).ok_or_else(|| {
                    candle_core::Error::Msg(format!(
                        "Foundation tensor shape product overflows for {name}"
                    ))
                })
            })
        };
        let expected = [
            product(
                "atom_features",
                &[
                    self.batch_size,
                    self.max_sequence_len,
                    self.max_atoms_per_residue,
                    self.atom_feature_dim,
                ],
            )?,
            product(
                "adjacency",
                &[
                    self.batch_size,
                    self.max_sequence_len,
                    self.max_atoms_per_residue,
                    self.max_atoms_per_residue,
                ],
            )?,
            product(
                "atom_mask",
                &[
                    self.batch_size,
                    self.max_sequence_len,
                    self.max_atoms_per_residue,
                ],
            )?,
            product("residue_ids", &[self.batch_size, self.max_sequence_len])?,
            product("residue_mask", &[self.batch_size, self.max_sequence_len])?,
            self.batch_size,
            self.batch_size,
            self.batch_size,
            self.batch_size,
            self.batch_size,
            self.batch_size,
            self.batch_size,
            self.batch_size,
        ];
        let actual = [
            self.atom_features.len(),
            self.adjacency.len(),
            self.atom_mask.len(),
            self.residue_ids.len(),
            self.residue_mask.len(),
            self.instrument_ids.len(),
            self.charge.len(),
            self.charge_present.len(),
            self.precursor_mz.len(),
            self.precursor_mz_present.len(),
            self.nce.len(),
            self.nce_present.len(),
            self.instrument_present.len(),
        ];
        if expected != actual {
            candle_core::bail!(
                "Foundation tensor payload lengths do not match declared shapes: expected {:?}, got {:?}",
                expected,
                actual
            );
        }
        Ok(())
    }
}

/// Tensorized peptide batch used by [`crate::foundation::PeptideFoundationEncoder`].
#[derive(Debug, Clone)]
pub struct FoundationBatch {
    /// Atom descriptors with shape `[batch, residues, atoms, atom_features]`.
    pub atom_features: Tensor,
    /// Bond-order adjacency with shape `[batch, residues, atoms, atoms]`.
    pub adjacency: Tensor,
    /// Atom mask with shape `[batch, residues, atoms]`.
    pub atom_mask: Tensor,
    /// Residue token ids with shape `[batch, residues]`.
    pub residue_ids: Tensor,
    /// Residue mask with shape `[batch, residues]`.
    pub residue_mask: Tensor,
}

/// CPU-side featurizer for canonical residue chemistry.
#[derive(Debug, Clone)]
pub struct PeptideGraphFeaturizer {
    config: FoundationFeaturizerConfig,
}

impl PeptideGraphFeaturizer {
    /// Create a featurizer and validate the model configuration.
    pub fn new(config: FoundationFeaturizerConfig) -> Result<Self> {
        config.validate().map_err(candle_core::Error::Msg)?;
        Ok(Self { config })
    }

    /// Convert a peptide batch into dense graph tensors on `device`.
    pub fn featurize(
        &self,
        peptides: &[PeptidoformInput],
        device: &Device,
    ) -> Result<FoundationBatch> {
        let b = peptides.len();
        let l = self.config.max_sequence_len;
        let a = self.config.max_atoms_per_residue;
        let f = self.config.atom_feature_dim;

        let product = |name: &str, factors: &[usize]| {
            factors.iter().try_fold(1usize, |value, factor| {
                value.checked_mul(*factor).ok_or_else(|| {
                    candle_core::Error::Msg(format!(
                        "Foundation tensor allocation size overflows for {name}"
                    ))
                })
            })
        };
        let atom_features_len = product("atom_features", &[b, l, a, f])?;
        let adjacency_len = product("adjacency", &[b, l, a, a])?;
        let atom_mask_len = product("atom_mask", &[b, l, a])?;
        let residue_len = product("residue tensors", &[b, l])?;

        let mut atom_features = vec![0.0f32; atom_features_len];
        let mut adjacency = vec![0.0f32; adjacency_len];
        let mut atom_mask = vec![0.0f32; atom_mask_len];
        let mut residue_ids = vec![0u32; residue_len];
        let mut residue_mask = vec![0.0f32; residue_len];

        for (batch_idx, peptide) in peptides.iter().enumerate() {
            let residues: Vec<char> = peptide.sequence.chars().collect();
            if residues.len() > l {
                candle_core::bail!(
                    "peptide length {} exceeds configured maximum {} for {}",
                    residues.len(),
                    l,
                    peptide.sequence
                );
            }

            if let Some(m) = peptide
                .modifications
                .iter()
                .find(|m| m.residue_index >= residues.len())
            {
                candle_core::bail!(
                    "modification residue index {} is outside peptide {} (length {})",
                    m.residue_index,
                    peptide.sequence,
                    residues.len()
                );
            }

            if let Some(m) = peptide.modifications.iter().find(|m| match m.site {
                FoundationModificationSite::Residue(index) => index != m.residue_index,
                FoundationModificationSite::NTerm => m.residue_index != 0,
                FoundationModificationSite::CTerm => m.residue_index + 1 != residues.len(),
            }) {
                candle_core::bail!(
                    "modification site {:?} does not match residue index {} in peptide {}",
                    m.site,
                    m.residue_index,
                    peptide.sequence
                );
            }

            for (residue_idx, residue) in residues.iter().copied().enumerate() {
                let mut graph = residue_graph(residue).ok_or_else(|| {
                    candle_core::Error::Msg(format!("unsupported amino acid '{residue}'"))
                })?;
                for modification in peptide
                    .modifications
                    .iter()
                    .filter(|m| m.residue_index == residue_idx)
                {
                    let applied_exactly = exact_graph_modification_for(residue, modification)
                        .is_some_and(|kind| graph.apply_exact_modification(kind));
                    if !applied_exactly {
                        graph.add_mass_delta_modification(modification.mass_delta);
                    }
                }
                if graph.atoms.len() > a {
                    candle_core::bail!(
                        "residue {} at index {} needs {} atom slots, configured maximum is {}",
                        residue,
                        residue_idx,
                        graph.atoms.len(),
                        a
                    );
                }

                residue_ids[batch_idx * l + residue_idx] = residue_token_id(residue) as u32;
                residue_mask[batch_idx * l + residue_idx] = 1.0;
                let is_n_terminal = residue_idx == 0;
                let is_c_terminal = residue_idx + 1 == residues.len();

                for (atom_idx, atom) in graph.atoms.iter().enumerate() {
                    atom_mask[(batch_idx * l + residue_idx) * a + atom_idx] = 1.0;
                    let features = atom.features(is_n_terminal, is_c_terminal);
                    let base = ((batch_idx * l + residue_idx) * a + atom_idx) * f;
                    atom_features[base..base + ATOM_FEATURE_DIM].copy_from_slice(&features);
                }

                // Add self-loops plus symmetric bond-order weights.  The graph
                // encoder normalizes rows before message passing.
                for atom_idx in 0..graph.atoms.len() {
                    let index = ((batch_idx * l + residue_idx) * a + atom_idx) * a + atom_idx;
                    adjacency[index] = 1.0;
                }
                for edge in &graph.bonds {
                    let base = (batch_idx * l + residue_idx) * a * a;
                    adjacency[base + edge.source * a + edge.target] = edge.order;
                    adjacency[base + edge.target * a + edge.source] = edge.order;
                }
            }
        }

        Ok(FoundationBatch {
            atom_features: Tensor::from_vec(atom_features, (b, l, a, f), device)?,
            adjacency: Tensor::from_vec(adjacency, (b, l, a, a), device)?,
            atom_mask: Tensor::from_vec(atom_mask, (b, l, a), device)?,
            residue_ids: Tensor::from_vec(residue_ids, (b, l), device)?.to_dtype(DType::U32)?,
            residue_mask: Tensor::from_vec(residue_mask, (b, l), device)?,
        })
    }

    pub fn featurize_data(&self, peptides: &[PeptidoformInput]) -> Result<FoundationTensorBatch> {
        let batch = self.featurize(peptides, &Device::Cpu)?;
        let data = FoundationTensorBatch {
            batch_size: peptides.len(),
            max_sequence_len: self.config.max_sequence_len,
            max_atoms_per_residue: self.config.max_atoms_per_residue,
            atom_feature_dim: self.config.atom_feature_dim,
            atom_features: batch.atom_features.flatten_all()?.to_vec1()?,
            adjacency: batch.adjacency.flatten_all()?.to_vec1()?,
            atom_mask: batch.atom_mask.flatten_all()?.to_vec1()?,
            residue_ids: batch.residue_ids.flatten_all()?.to_vec1()?,
            residue_mask: batch.residue_mask.flatten_all()?.to_vec1()?,
            instrument_ids: vec![0; peptides.len()],
            charge: vec![0.0; peptides.len()],
            charge_present: vec![0.0; peptides.len()],
            precursor_mz: vec![0.0; peptides.len()],
            precursor_mz_present: vec![0.0; peptides.len()],
            nce: vec![0.0; peptides.len()],
            nce_present: vec![0.0; peptides.len()],
            instrument_present: vec![0.0; peptides.len()],
        };
        data.validate()?;
        Ok(data)
    }
}

/// Stable residue vocabulary used by the learned sequence embedding.
pub fn residue_token_id(residue: char) -> usize {
    match residue {
        'A' => 1,
        'C' => 2,
        'D' => 3,
        'E' => 4,
        'F' => 5,
        'G' => 6,
        'H' => 7,
        'I' => 8,
        'K' => 9,
        'L' => 10,
        'M' => 11,
        'N' => 12,
        'P' => 13,
        'Q' => 14,
        'R' => 15,
        'S' => 16,
        'T' => 17,
        'V' => 18,
        'W' => 19,
        'Y' => 20,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overflowing_declared_shape_is_rejected() {
        let batch = FoundationTensorBatch {
            batch_size: 16,
            max_sequence_len: 1 << 60,
            max_atoms_per_residue: 24,
            atom_feature_dim: 12,
            atom_features: Vec::new(),
            adjacency: Vec::new(),
            atom_mask: Vec::new(),
            residue_ids: Vec::new(),
            residue_mask: Vec::new(),
            instrument_ids: vec![0; 16],
            charge: vec![0.; 16],
            charge_present: vec![0.; 16],
            precursor_mz: vec![0.; 16],
            precursor_mz_present: vec![0.; 16],
            nce: vec![0.; 16],
            nce_present: vec![0.; 16],
            instrument_present: vec![0.; 16],
        };
        let error = batch.validate().unwrap_err();
        assert!(error.to_string().contains("overflows"), "{error}");
    }
    use crate::FoundationFeaturizerConfig;

    #[test]
    fn out_of_range_modification_index_is_rejected() {
        let featurizer =
            PeptideGraphFeaturizer::new(FoundationFeaturizerConfig::default()).unwrap();
        let peptide = |index| PeptidoformInput {
            sequence: "AC".into(),
            modifications: vec![FoundationModification::mass_delta(index, 79.96633)],
        };
        assert!(featurizer.featurize_data(&[peptide(1)]).is_ok());
        let error = featurizer.featurize_data(&[peptide(2)]).unwrap_err();
        assert!(error.to_string().contains("outside peptide"));
    }

    #[test]
    fn unmodified_peptide_preserves_explicit_context_fields() {
        let featurizer =
            PeptideGraphFeaturizer::new(FoundationFeaturizerConfig::default()).unwrap();
        let batch = featurizer
            .featurize_data(&[PeptidoformInput::unmodified("PEPTIDE")])
            .unwrap();
        assert_eq!(batch.batch_size, 1);
        assert_eq!(batch.instrument_ids, vec![0]);
        assert_eq!(batch.charge_present, vec![0.0]);
        assert_eq!(batch.precursor_mz_present, vec![0.0]);
        assert_eq!(batch.nce_present, vec![0.0]);
        assert_eq!(batch.instrument_present, vec![0.0]);
        batch.validate().unwrap();
    }

    #[test]
    fn canonical_and_open_modifications_are_accepted() {
        let featurizer =
            PeptideGraphFeaturizer::new(FoundationFeaturizerConfig::default()).unwrap();
        let peptide = PeptidoformInput {
            sequence: "CM".into(),
            modifications: vec![
                FoundationModification::unimod(
                    FoundationModificationSite::Residue(0),
                    0,
                    4,
                    57.021,
                ),
                FoundationModification::mass_delta(1, 12.3),
            ],
        };
        let batch = featurizer.featurize_data(&[peptide]).unwrap();
        assert_eq!(batch.residue_ids[..2], [2, 11]);
        assert!(batch.atom_mask.iter().any(|value| *value > 0.0));
    }

    #[test]
    fn oversized_peptide_is_rejected() {
        let config = FoundationFeaturizerConfig {
            max_sequence_len: 2,
            ..Default::default()
        };
        let featurizer = PeptideGraphFeaturizer::new(config).unwrap();
        assert!(
            featurizer
                .featurize_data(&[PeptidoformInput::unmodified("PEP")])
                .is_err()
        );
    }

    #[test]
    fn tensor_validation_rejects_overflowing_shape_products() {
        let batch = FoundationTensorBatch {
            batch_size: 2,
            max_sequence_len: usize::MAX / 2 + 1,
            max_atoms_per_residue: 1,
            atom_feature_dim: 1,
            atom_features: Vec::new(),
            adjacency: Vec::new(),
            atom_mask: Vec::new(),
            residue_ids: Vec::new(),
            residue_mask: Vec::new(),
            instrument_ids: vec![0; 2],
            charge: vec![0.0; 2],
            charge_present: vec![0.0; 2],
            precursor_mz: vec![0.0; 2],
            precursor_mz_present: vec![0.0; 2],
            nce: vec![0.0; 2],
            nce_present: vec![0.0; 2],
            instrument_present: vec![0.0; 2],
        };
        assert!(batch.validate().is_err());
    }

    #[test]
    fn featurize_rejects_overflowing_allocation_sizes() {
        let featurizer = PeptideGraphFeaturizer::new(FoundationFeaturizerConfig {
            max_sequence_len: usize::MAX / 2 + 1,
            ..Default::default()
        })
        .unwrap();
        assert!(
            featurizer
                .featurize(
                    &[
                        PeptidoformInput::unmodified("A"),
                        PeptidoformInput::unmodified("A")
                    ],
                    &Device::Cpu
                )
                .is_err()
        );
    }

    #[test]
    fn modification_site_must_match_residue_index() {
        let featurizer =
            PeptideGraphFeaturizer::new(FoundationFeaturizerConfig::default()).unwrap();
        for modification in [
            FoundationModification::mass_delta_at_site(
                FoundationModificationSite::Residue(0),
                1,
                1.0,
            ),
            FoundationModification::mass_delta_at_site(FoundationModificationSite::NTerm, 1, 1.0),
            FoundationModification::mass_delta_at_site(FoundationModificationSite::CTerm, 0, 1.0),
        ] {
            let peptide = PeptidoformInput {
                sequence: "AC".into(),
                modifications: vec![modification],
            };
            assert!(featurizer.featurize_data(&[peptide]).is_err());
        }
    }
}
