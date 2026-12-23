//! Spectrum-conditioned discrete diffusion for inverse peptide generation.
//!
//! The first implementation operates in residue/PTM token space and keeps the
//! existing chemistry-aware peptide graph encoder unchanged. The inverse model
//! consumes *observed* centroided MS/MS peaks, precursor m/z/charge, a noised
//! peptide-token sequence, and a diffusion timestep. It predicts the clean token
//! identity at every active sequence position.
//!
//! This is intentionally an x0-parameterized multinomial denoising scaffold.
//! Candidate initialization, exact reverse-posterior sampling, top-k generation,
//! cycle consistency, and forward-model rescoring are subsequent milestones.

use super::chemistry::common_unimod_definition;
use super::featurize::{exact_graph_modification_for, Modification, ModificationSite, Peptidoform};
use super::layers::PeptideTransformerBlock;
use super::spectrum::{FoundationSpectrumBatch, FoundationSpectrumConfig};
use candle_core::{Module, ModuleT, Result, Tensor};
use candle_nn::{self as nn, Dropout, Linear, VarBuilder};
use redeem_core::mass::residue_mass;
use redeem_nn::layers::{LayerNorm, MultiHeadCrossAttention, MultiHeadSelfAttention};
use serde::{Deserialize, Serialize};

/// Padding token; never diffused or scored.
pub const FOUNDATION_DIFFUSION_PAD: u32 = 0;
/// Explicit unknown/noise token available to the multinomial corruption process.
pub const FOUNDATION_DIFFUSION_MASK: u32 = 1;
/// End-of-peptidoform token.
pub const FOUNDATION_DIFFUSION_EOS: u32 = 2;
/// First amino-acid token id.
pub const FOUNDATION_DIFFUSION_FIRST_RESIDUE: u32 = 3;
/// Peptide N-terminal UniMod:1 acetyl marker.
pub const FOUNDATION_DIFFUSION_NTERM_ACETYL: u32 = 23;
/// Residue-local UniMod:1 acetyl marker.
pub const FOUNDATION_DIFFUSION_RESIDUE_ACETYL: u32 = 24;
/// Residue-local UniMod:4 carbamidomethyl marker.
pub const FOUNDATION_DIFFUSION_CARBAMIDOMETHYL: u32 = 25;
/// Residue-local UniMod:7 deamidated marker.
pub const FOUNDATION_DIFFUSION_DEAMIDATED: u32 = 26;
/// Residue-local UniMod:35 oxidation marker.
pub const FOUNDATION_DIFFUSION_OXIDATION: u32 = 27;
/// Legacy dedicated UniMod:21 phosphorylation marker. Retained only for
/// backwards-compatible closed-lane checkpoints; v0.26.1 open-PTM training
/// does not emit this token.
pub const FOUNDATION_DIFFUSION_PHOSPHO: u32 = 28;
/// Generic peptide N-terminal modification marker used by the open-PTM lane.
pub const FOUNDATION_DIFFUSION_OPEN_NTERM_MOD: u32 = 29;
/// Generic residue-local modification marker used by the open-PTM lane.
pub const FOUNDATION_DIFFUSION_OPEN_RESIDUE_MOD: u32 = 30;
/// Generic peptide C-terminal modification marker used by the open-PTM lane.
pub const FOUNDATION_DIFFUSION_OPEN_CTERM_MOD: u32 = 31;
/// Legacy fixed-PTM vocabulary size, retained for closed-lane checkpoint compatibility.
pub const FOUNDATION_DIFFUSION_VOCAB_SIZE: usize = 29;
/// v0.26.1 open-PTM vocabulary size. The three additional classes encode only
/// modification attachment scope; signed mass identity is continuous.
pub const FOUNDATION_OPEN_PTM_VOCAB_SIZE: usize = 32;
/// Scale used to normalize signed modification masses for neural regression.
/// This is a scale, not a bound: arbitrary finite mass shifts remain encodable.
pub const FOUNDATION_OPEN_PTM_MASS_SCALE_DA: f64 = 500.0;

/// Configuration for the first spectrum-conditioned peptide diffusion model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct FoundationDiffusionConfig {
    /// Maximum number of residue/PTM/EOS tokens.
    pub max_tokens: usize,
    /// Shared spectrum/decoder hidden width.
    pub model_dim: usize,
    /// Number of self/cross-attention heads.
    pub num_attention_heads: usize,
    /// Feed-forward hidden width.
    pub feed_forward_dim: usize,
    /// Spectrum-encoder Transformer layers.
    pub spectrum_layers: usize,
    /// Spectrum-conditioned denoising layers.
    pub decoder_layers: usize,
    /// Dropout probability.
    pub dropout: f32,
    /// Number of discrete diffusion/refinement steps.
    pub diffusion_steps: usize,
    /// First-step categorical replacement probability.
    pub beta_start: f64,
    /// Final-step categorical replacement probability.
    pub beta_end: f64,
    /// Observed-spectrum packing configuration.
    pub spectrum: FoundationSpectrumConfig,
    /// Default hard precursor neutral-mass tolerance for candidate filtering.
    pub precursor_mass_tolerance_da: f64,
}

impl Default for FoundationDiffusionConfig {
    fn default() -> Self {
        Self {
            max_tokens: 80,
            model_dim: 192,
            num_attention_heads: 4,
            feed_forward_dim: 768,
            spectrum_layers: 4,
            decoder_layers: 4,
            dropout: 0.05,
            diffusion_steps: 20,
            beta_start: 0.02,
            beta_end: 0.35,
            spectrum: FoundationSpectrumConfig::default(),
            precursor_mass_tolerance_da: 0.05,
        }
    }
}

impl FoundationDiffusionConfig {
    /// Validate model/schedule dimensions.
    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.max_tokens < 3 {
            return Err("foundation diffusion max_tokens must be at least 3".into());
        }
        if self.num_attention_heads == 0 {
            return Err("foundation diffusion num_attention_heads must be positive".into());
        }
        if self.model_dim == 0 || self.model_dim % self.num_attention_heads != 0 {
            return Err(
                "foundation diffusion model_dim must be positive and divisible by num_attention_heads"
                    .into(),
            );
        }
        if self.feed_forward_dim == 0 || self.spectrum_layers == 0 || self.decoder_layers == 0 {
            return Err("foundation diffusion layer dimensions/counts must be positive".into());
        }
        if !(0.0 <= self.dropout && self.dropout < 1.0) {
            return Err("foundation diffusion dropout must be in [0, 1)".into());
        }
        if self.diffusion_steps == 0 {
            return Err("foundation diffusion diffusion_steps must be positive".into());
        }
        if !(self.beta_start > 0.0
            && self.beta_start < 1.0
            && self.beta_end > 0.0
            && self.beta_end < 1.0
            && self.beta_start <= self.beta_end)
        {
            return Err(
                "foundation diffusion beta schedule must satisfy 0 < beta_start <= beta_end < 1"
                    .into(),
            );
        }
        if !(self.precursor_mass_tolerance_da > 0.0 && self.precursor_mass_tolerance_da.is_finite())
        {
            return Err(
                "foundation diffusion precursor mass tolerance must be positive and finite".into(),
            );
        }
        self.spectrum.validate()?;
        Ok(())
    }

    /// Linear per-step categorical replacement probability, using one-based timesteps.
    pub fn beta(&self, timestep: usize) -> std::result::Result<f64, String> {
        if timestep == 0 || timestep > self.diffusion_steps {
            return Err(format!(
                "foundation diffusion timestep {timestep} is outside 1..={}",
                self.diffusion_steps
            ));
        }
        if self.diffusion_steps == 1 {
            return Ok(self.beta_end);
        }
        let fraction = (timestep - 1) as f64 / (self.diffusion_steps - 1) as f64;
        Ok(self.beta_start + fraction * (self.beta_end - self.beta_start))
    }

    /// Cumulative clean-token retention probability `alpha_bar_t`.
    pub fn alpha_bar(&self, timestep: usize) -> std::result::Result<f64, String> {
        if timestep == 0 || timestep > self.diffusion_steps {
            return Err(format!(
                "foundation diffusion timestep {timestep} is outside 1..={}",
                self.diffusion_steps
            ));
        }
        let mut value = 1.0;
        for step in 1..=timestep {
            value *= 1.0 - self.beta(step)?;
        }
        Ok(value)
    }
}

/// Initial extensible residue/PTM vocabulary.
///
/// PTM markers are separate sequence tokens rather than atom-graph states. A
/// residue-local PTM marker follows the residue it modifies. N-terminal acetyl
/// precedes the first residue. The current vocabulary exactly covers the four
/// canonical modification families observed in the validated OpenSWATH/IP2
/// corpus; unsupported PTMs fail explicitly rather than being silently dropped.
/// One open-PTM encoded peptide row. Generic modification tokens preserve the
/// attachment site while `modification_mass_scaled` preserves arbitrary signed
/// mass shifts without expanding the discrete vocabulary.
#[derive(Debug, Clone, PartialEq)]
pub struct FoundationOpenPtmTokenRow {
    /// Padded token row.
    pub tokens: Vec<u32>,
    /// Signed mass delta / `mass_scale_da` at generic modification positions.
    pub modification_mass_scaled: Vec<f32>,
    /// 1 at generic modification positions, else 0.
    pub modification_mask: Vec<f32>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct FoundationDiffusionVocabulary;

impl FoundationDiffusionVocabulary {
    /// Vocabulary size.
    pub const fn size(self) -> usize {
        FOUNDATION_DIFFUSION_VOCAB_SIZE
    }

    /// Vocabulary size for the open-PTM representation.
    pub const fn open_ptm_size(self) -> usize {
        FOUNDATION_OPEN_PTM_VOCAB_SIZE
    }

    /// Encode one peptidoform and append EOS/padding to `max_tokens`.
    pub fn encode(
        self,
        peptide: &Peptidoform,
        max_tokens: usize,
    ) -> std::result::Result<Vec<u32>, String> {
        let residues: Vec<char> = peptide.sequence.chars().collect();
        if residues.is_empty() {
            return Err("diffusion vocabulary cannot encode an empty peptide".into());
        }

        let mut tokens = Vec::with_capacity(max_tokens);
        let mut nterm_mods: Vec<&Modification> = peptide
            .modifications
            .iter()
            .filter(|modification| modification.site == ModificationSite::NTerm)
            .collect();
        nterm_mods.sort_by_key(|modification| modification.unimod_id.unwrap_or(u32::MAX));
        for modification in nterm_mods {
            match modification.unimod_id {
                Some(1) => tokens.push(FOUNDATION_DIFFUSION_NTERM_ACETYL),
                _ => {
                    return Err(format!(
                        "diffusion vocabulary does not yet support N-terminal {}",
                        modification.identity_label()
                    ))
                }
            }
        }

        for (residue_index, residue) in residues.iter().copied().enumerate() {
            tokens.push(residue_diffusion_token(residue).ok_or_else(|| {
                format!("diffusion vocabulary does not support residue '{residue}'")
            })?);
            let mut modifications: Vec<&Modification> = peptide
                .modifications
                .iter()
                .filter(|modification| {
                    modification.site == ModificationSite::Residue(residue_index)
                })
                .collect();
            modifications.sort_by_key(|modification| modification.unimod_id.unwrap_or(u32::MAX));
            for modification in modifications {
                let phospho_site_ok =
                    modification.unimod_id == Some(21) && matches!(residue, 'S' | 'T' | 'Y');
                if exact_graph_modification_for(residue, modification).is_none() && !phospho_site_ok
                {
                    return Err(format!(
                        "diffusion vocabulary cannot encode {} on residue {}",
                        modification.identity_label(),
                        residue
                    ));
                }
                tokens.push(residue_modification_token(modification)?);
            }
        }

        if let Some(modification) = peptide
            .modifications
            .iter()
            .find(|modification| modification.site == ModificationSite::CTerm)
        {
            return Err(format!(
                "diffusion vocabulary does not yet support C-terminal {}",
                modification.identity_label()
            ));
        }

        tokens.push(FOUNDATION_DIFFUSION_EOS);
        if tokens.len() > max_tokens {
            return Err(format!(
                "diffusion token length {} exceeds configured maximum {} for {}",
                tokens.len(),
                max_tokens,
                peptide.sequence
            ));
        }
        tokens.resize(max_tokens, FOUNDATION_DIFFUSION_PAD);
        Ok(tokens)
    }

    /// Encode any finite mass-shift modification with a generic site token plus
    /// continuous signed mass sidecar. No UniMod allow-list is consulted.
    pub fn encode_open_ptm(
        self,
        peptide: &Peptidoform,
        max_tokens: usize,
        mass_scale_da: f64,
    ) -> std::result::Result<FoundationOpenPtmTokenRow, String> {
        if !(mass_scale_da > 0.0 && mass_scale_da.is_finite()) {
            return Err("open-PTM mass scale must be positive and finite".into());
        }
        let residues: Vec<char> = peptide.sequence.chars().collect();
        if residues.is_empty() {
            return Err("diffusion vocabulary cannot encode an empty peptide".into());
        }
        let mut tokens = Vec::with_capacity(max_tokens);
        let mut masses = Vec::with_capacity(max_tokens);
        let mut masks = Vec::with_capacity(max_tokens);
        let mut push = |token: u32, mass: Option<f32>| -> std::result::Result<(), String> {
            tokens.push(token);
            if let Some(mass) = mass {
                if !mass.is_finite() {
                    return Err("open-PTM encoder received a non-finite modification mass".into());
                }
                masses.push((f64::from(mass) / mass_scale_da) as f32);
                masks.push(1.0);
            } else {
                masses.push(0.0);
                masks.push(0.0);
            }
            Ok(())
        };

        let mut nterm: Vec<&Modification> = peptide
            .modifications
            .iter()
            .filter(|m| m.site == ModificationSite::NTerm)
            .collect();
        sort_open_modifications(&mut nterm);
        for modification in nterm {
            push(
                FOUNDATION_DIFFUSION_OPEN_NTERM_MOD,
                Some(modification.mass_delta),
            )?;
        }

        for (residue_index, residue) in residues.iter().copied().enumerate() {
            push(
                residue_diffusion_token(residue).ok_or_else(|| {
                    format!("diffusion vocabulary does not support residue '{residue}'")
                })?,
                None,
            )?;
            let mut modifications: Vec<&Modification> = peptide
                .modifications
                .iter()
                .filter(|m| m.site == ModificationSite::Residue(residue_index))
                .collect();
            sort_open_modifications(&mut modifications);
            for modification in modifications {
                push(
                    FOUNDATION_DIFFUSION_OPEN_RESIDUE_MOD,
                    Some(modification.mass_delta),
                )?;
            }
        }

        let mut cterm: Vec<&Modification> = peptide
            .modifications
            .iter()
            .filter(|m| m.site == ModificationSite::CTerm)
            .collect();
        sort_open_modifications(&mut cterm);
        for modification in cterm {
            push(
                FOUNDATION_DIFFUSION_OPEN_CTERM_MOD,
                Some(modification.mass_delta),
            )?;
        }
        push(FOUNDATION_DIFFUSION_EOS, None)?;
        if tokens.len() > max_tokens {
            return Err(format!(
                "open-PTM diffusion token length {} exceeds configured maximum {} for {}",
                tokens.len(),
                max_tokens,
                peptide.sequence
            ));
        }
        tokens.resize(max_tokens, FOUNDATION_DIFFUSION_PAD);
        masses.resize(max_tokens, 0.0);
        masks.resize(max_tokens, 0.0);
        Ok(FoundationOpenPtmTokenRow {
            tokens,
            modification_mass_scaled: masses,
            modification_mask: masks,
        })
    }

    /// Decode an open-PTM row. Generic modifications are reconstructed as
    /// explicit site-local mass shifts; exact UniMod identity is intentionally
    /// not required for the open representation.
    pub fn decode_open_ptm(
        self,
        tokens: &[u32],
        modification_mass_scaled: &[f32],
        mass_scale_da: f64,
    ) -> std::result::Result<Peptidoform, String> {
        if tokens.len() != modification_mass_scaled.len() {
            return Err("open-PTM decode token/mass lengths differ".into());
        }
        let mut sequence = String::new();
        let mut modifications = Vec::new();
        let mut saw_eos = false;
        for (position, (&token, &scaled_mass)) in
            tokens.iter().zip(modification_mass_scaled).enumerate()
        {
            match token {
                FOUNDATION_DIFFUSION_PAD => break,
                FOUNDATION_DIFFUSION_MASK => {
                    return Err("cannot decode MASK in open-PTM row".into())
                }
                FOUNDATION_DIFFUSION_EOS => {
                    saw_eos = true;
                    break;
                }
                FOUNDATION_DIFFUSION_OPEN_NTERM_MOD => {
                    if !sequence.is_empty() {
                        return Err("open N-terminal modification must precede residues".into());
                    }
                    modifications.push(Modification::mass_delta_at_site(
                        ModificationSite::NTerm,
                        0,
                        (f64::from(scaled_mass) * mass_scale_da) as f32,
                    ));
                }
                FOUNDATION_DIFFUSION_OPEN_RESIDUE_MOD => {
                    let residue_index =
                        sequence.chars().count().checked_sub(1).ok_or_else(|| {
                            "open residue modification appeared before a residue".to_string()
                        })?;
                    modifications.push(Modification::mass_delta(
                        residue_index,
                        (f64::from(scaled_mass) * mass_scale_da) as f32,
                    ));
                }
                FOUNDATION_DIFFUSION_OPEN_CTERM_MOD => {
                    let residue_index =
                        sequence.chars().count().checked_sub(1).ok_or_else(|| {
                            "open C-terminal modification appeared before a residue".to_string()
                        })?;
                    modifications.push(Modification::mass_delta_at_site(
                        ModificationSite::CTerm,
                        residue_index,
                        (f64::from(scaled_mass) * mass_scale_da) as f32,
                    ));
                }
                _ => {
                    let residue = diffusion_token_residue(token).ok_or_else(|| {
                        format!("unsupported token {token} at open-PTM position {position}")
                    })?;
                    sequence.push(residue);
                }
            }
        }
        if !saw_eos {
            return Err("open-PTM token row did not contain EOS".into());
        }
        if sequence.is_empty() {
            return Err("open-PTM row decoded to an empty peptide".into());
        }
        Ok(Peptidoform {
            sequence,
            modifications,
        })
    }

    /// Decode one token row into a chemistry-aware peptidoform.
    pub fn decode(self, tokens: &[u32]) -> std::result::Result<Peptidoform, String> {
        let mut sequence = String::new();
        let mut modifications = Vec::new();
        let mut saw_eos = false;

        for &token in tokens {
            match token {
                FOUNDATION_DIFFUSION_PAD => break,
                FOUNDATION_DIFFUSION_MASK => {
                    return Err("cannot decode a peptide containing MASK tokens".into())
                }
                FOUNDATION_DIFFUSION_EOS => {
                    saw_eos = true;
                    break;
                }
                FOUNDATION_DIFFUSION_NTERM_ACETYL => {
                    if !sequence.is_empty() {
                        return Err("N-terminal acetyl token must precede residues".into());
                    }
                    let definition = common_unimod_definition(1)
                        .ok_or_else(|| "UniMod:1 definition is unavailable".to_string())?;
                    modifications.push(Modification::unimod(
                        ModificationSite::NTerm,
                        0,
                        1,
                        definition.mass_delta,
                    ));
                }
                FOUNDATION_DIFFUSION_RESIDUE_ACETYL
                | FOUNDATION_DIFFUSION_CARBAMIDOMETHYL
                | FOUNDATION_DIFFUSION_DEAMIDATED
                | FOUNDATION_DIFFUSION_OXIDATION
                | FOUNDATION_DIFFUSION_PHOSPHO => {
                    let residue_index =
                        sequence.chars().count().checked_sub(1).ok_or_else(|| {
                            "residue PTM token appeared before any residue".to_string()
                        })?;
                    let unimod_id = match token {
                        FOUNDATION_DIFFUSION_RESIDUE_ACETYL => 1,
                        FOUNDATION_DIFFUSION_CARBAMIDOMETHYL => 4,
                        FOUNDATION_DIFFUSION_DEAMIDATED => 7,
                        FOUNDATION_DIFFUSION_OXIDATION => 35,
                        FOUNDATION_DIFFUSION_PHOSPHO => 21,
                        _ => unreachable!(),
                    };
                    let definition = common_unimod_definition(unimod_id)
                        .ok_or_else(|| format!("UniMod:{unimod_id} definition is unavailable"))?;
                    let residue = sequence
                        .chars()
                        .nth(residue_index)
                        .ok_or_else(|| "diffusion PTM residue index is invalid".to_string())?;
                    let modification = Modification::unimod(
                        ModificationSite::Residue(residue_index),
                        residue_index,
                        unimod_id,
                        definition.mass_delta,
                    );
                    let valid = exact_graph_modification_for(residue, &modification).is_some()
                        || (unimod_id == 21 && matches!(residue, 'S' | 'T' | 'Y'));
                    if !valid {
                        return Err(format!(
                            "diffusion token {} is not valid on residue {}",
                            self.token_label(token),
                            residue
                        ));
                    }
                    modifications.push(modification);
                }
                _ => {
                    let residue = diffusion_token_residue(token)
                        .ok_or_else(|| format!("unknown diffusion token id {token}"))?;
                    sequence.push(residue);
                }
            }
        }

        if !saw_eos {
            return Err("diffusion peptide token sequence did not contain EOS".into());
        }
        if sequence.is_empty() {
            return Err("diffusion token sequence decoded to an empty peptide".into());
        }
        Ok(Peptidoform {
            sequence,
            modifications,
        })
    }

    /// Human-readable token label for diagnostics.
    pub fn token_label(self, token: u32) -> &'static str {
        match token {
            FOUNDATION_DIFFUSION_PAD => "PAD",
            FOUNDATION_DIFFUSION_MASK => "MASK",
            FOUNDATION_DIFFUSION_EOS => "EOS",
            FOUNDATION_DIFFUSION_NTERM_ACETYL => "[N-term UniMod:1]",
            FOUNDATION_DIFFUSION_RESIDUE_ACETYL => "[UniMod:1]",
            FOUNDATION_DIFFUSION_CARBAMIDOMETHYL => "[UniMod:4]",
            FOUNDATION_DIFFUSION_DEAMIDATED => "[UniMod:7]",
            FOUNDATION_DIFFUSION_OXIDATION => "[UniMod:35]",
            FOUNDATION_DIFFUSION_PHOSPHO => "[UniMod:21]",
            FOUNDATION_DIFFUSION_OPEN_NTERM_MOD => "[OPEN_NTERM_MOD]",
            FOUNDATION_DIFFUSION_OPEN_RESIDUE_MOD => "[OPEN_RESIDUE_MOD]",
            FOUNDATION_DIFFUSION_OPEN_CTERM_MOD => "[OPEN_CTERM_MOD]",
            3 => "A",
            4 => "C",
            5 => "D",
            6 => "E",
            7 => "F",
            8 => "G",
            9 => "H",
            10 => "I",
            11 => "K",
            12 => "L",
            13 => "M",
            14 => "N",
            15 => "P",
            16 => "Q",
            17 => "R",
            18 => "S",
            19 => "T",
            20 => "V",
            21 => "W",
            22 => "Y",
            _ => "UNKNOWN",
        }
    }
}

pub fn residue_diffusion_token(residue: char) -> Option<u32> {
    let offset = match residue {
        'A' => 0,
        'C' => 1,
        'D' => 2,
        'E' => 3,
        'F' => 4,
        'G' => 5,
        'H' => 6,
        'I' => 7,
        'K' => 8,
        'L' => 9,
        'M' => 10,
        'N' => 11,
        'P' => 12,
        'Q' => 13,
        'R' => 14,
        'S' => 15,
        'T' => 16,
        'V' => 17,
        'W' => 18,
        'Y' => 19,
        _ => return None,
    };
    Some(FOUNDATION_DIFFUSION_FIRST_RESIDUE + offset)
}

pub fn diffusion_token_residue(token: u32) -> Option<char> {
    const RESIDUES: [char; 20] = [
        'A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V',
        'W', 'Y',
    ];
    let offset = token.checked_sub(FOUNDATION_DIFFUSION_FIRST_RESIDUE)? as usize;
    RESIDUES.get(offset).copied()
}

/// Return the amino-acid residue represented by one diffusion token.
pub fn foundation_diffusion_token_residue(token: u32) -> Option<char> {
    diffusion_token_residue(token)
}

/// Monoisotopic neutral-mass contribution of one clean diffusion token.
///
/// Residue tokens contribute residue masses, PTM markers contribute their
/// UniMod mass deltas, and EOS contributes zero. PAD/MASK do not describe a
/// clean peptide and therefore return `None`.
pub fn foundation_diffusion_token_mass_da(token: u32) -> Option<f64> {
    if token == FOUNDATION_DIFFUSION_EOS {
        return Some(0.0);
    }
    if let Some(residue) = diffusion_token_residue(token) {
        return residue_mass(residue);
    }
    match token {
        FOUNDATION_DIFFUSION_NTERM_ACETYL | FOUNDATION_DIFFUSION_RESIDUE_ACETYL => Some(42.010_565),
        FOUNDATION_DIFFUSION_CARBAMIDOMETHYL => Some(57.021_465),
        FOUNDATION_DIFFUSION_DEAMIDATED => Some(0.984_016),
        FOUNDATION_DIFFUSION_OXIDATION => Some(15.994_915),
        FOUNDATION_DIFFUSION_PHOSPHO => Some(79.966_33),
        _ => None,
    }
}

/// Whether a residue-local PTM diffusion token is chemically valid on a residue.
pub fn foundation_diffusion_residue_ptm_valid(token: u32, residue: char) -> bool {
    let unimod_id = match token {
        FOUNDATION_DIFFUSION_RESIDUE_ACETYL => 1,
        FOUNDATION_DIFFUSION_CARBAMIDOMETHYL => 4,
        FOUNDATION_DIFFUSION_DEAMIDATED => 7,
        FOUNDATION_DIFFUSION_OXIDATION => 35,
        FOUNDATION_DIFFUSION_PHOSPHO => 21,
        _ => return false,
    };
    let Some(definition) = common_unimod_definition(unimod_id) else {
        return false;
    };
    let modification = Modification::unimod(
        ModificationSite::Residue(0),
        0,
        unimod_id,
        definition.mass_delta,
    );
    exact_graph_modification_for(residue, &modification).is_some()
        || (unimod_id == 21 && matches!(residue, 'S' | 'T' | 'Y'))
}

/// Whether a token is one of the generic open-modification site markers.
pub fn foundation_diffusion_is_open_modification_token(token: u32) -> bool {
    matches!(
        token,
        FOUNDATION_DIFFUSION_OPEN_NTERM_MOD
            | FOUNDATION_DIFFUSION_OPEN_RESIDUE_MOD
            | FOUNDATION_DIFFUSION_OPEN_CTERM_MOD
    )
}

pub fn sort_open_modifications(modifications: &mut Vec<&Modification>) {
    modifications.sort_by(|left, right| {
        left.unimod_id
            .unwrap_or(u32::MAX)
            .cmp(&right.unimod_id.unwrap_or(u32::MAX))
            .then_with(|| left.mass_delta.total_cmp(&right.mass_delta))
    });
}

pub fn residue_modification_token(modification: &Modification) -> std::result::Result<u32, String> {
    match modification.unimod_id {
        Some(1) => Ok(FOUNDATION_DIFFUSION_RESIDUE_ACETYL),
        Some(4) => Ok(FOUNDATION_DIFFUSION_CARBAMIDOMETHYL),
        Some(7) => Ok(FOUNDATION_DIFFUSION_DEAMIDATED),
        Some(35) => Ok(FOUNDATION_DIFFUSION_OXIDATION),
        Some(21) => Ok(FOUNDATION_DIFFUSION_PHOSPHO),
        _ => Err(format!(
            "diffusion vocabulary does not yet support residue {}",
            modification.identity_label()
        )),
    }
}

/// Tensorized noised/clean token batch for x0 denoising training.
#[derive(Debug, Clone)]

pub struct FoundationSpectrumEncoding {
    /// Per-peak contextual embeddings `[batch, peaks, model_dim]`.
    pub peak_embeddings: Tensor,
    /// Mask-aware pooled spectrum embedding `[batch, model_dim]`.
    pub spectrum_embedding: Tensor,
}

/// Transformer spectrum encoder for observed peak features.
#[derive(Clone)]
pub struct FoundationSpectrumEncoder {
    input_projection: Linear,
    layers: Vec<PeptideTransformerBlock>,
    output_norm: LayerNorm,
}

impl FoundationSpectrumEncoder {
    /// Build the spectrum encoder.
    pub fn new(config: &FoundationDiffusionConfig, vb: VarBuilder<'_>) -> Result<Self> {
        let mut layers = Vec::with_capacity(config.spectrum_layers);
        for index in 0..config.spectrum_layers {
            layers.push(PeptideTransformerBlock::new(
                config.model_dim,
                config.num_attention_heads,
                config.feed_forward_dim,
                config.dropout,
                vb.pp(format!("layers.{index}")),
            )?);
        }
        Ok(Self {
            input_projection: nn::linear(
                config.spectrum.peak_feature_dim,
                config.model_dim,
                vb.pp("input_projection"),
            )?,
            layers,
            output_norm: LayerNorm::new(config.model_dim, 1e-5, vb.pp("output_norm"))?,
        })
    }

    /// Encode observed product-ion peaks and produce a pooled spectrum embedding.
    pub fn forward_t(
        &self,
        batch: &FoundationSpectrumBatch,
        train: bool,
    ) -> Result<FoundationSpectrumEncoding> {
        let mut hidden = self.input_projection.forward(&batch.peak_features)?;
        let (b, p, d) = hidden.dims3()?;
        let mask = batch.peak_mask.unsqueeze(2)?.broadcast_as((b, p, d))?;
        hidden = hidden.broadcast_mul(&mask)?;
        for layer in &self.layers {
            hidden = layer.forward_t(&hidden, &batch.peak_mask, train)?;
        }
        let peak_embeddings = self.output_norm.forward(&hidden)?.broadcast_mul(&mask)?;
        let summed = peak_embeddings.sum(1)?;
        let denominator = batch
            .peak_mask
            .sum(1)?
            .clamp(1.0, f64::INFINITY)?
            .unsqueeze(1)?;
        let spectrum_embedding = summed.broadcast_div(&denominator)?;
        Ok(FoundationSpectrumEncoding {
            peak_embeddings,
            spectrum_embedding,
        })
    }
}

/// One pre-norm spectrum-conditioned denoising block.
#[derive(Clone)]
pub struct SpectrumConditionedDiffusionBlock {
    self_norm: LayerNorm,
    self_attention: MultiHeadSelfAttention,
    cross_norm: LayerNorm,
    cross_attention: MultiHeadCrossAttention,
    ff_norm: LayerNorm,
    ff_in: Linear,
    ff_out: Linear,
    dropout: Dropout,
}

impl SpectrumConditionedDiffusionBlock {
    pub fn new(config: &FoundationDiffusionConfig, vb: VarBuilder<'_>) -> Result<Self> {
        Ok(Self {
            self_norm: LayerNorm::new(config.model_dim, 1e-5, vb.pp("self_norm"))?,
            self_attention: MultiHeadSelfAttention::new(
                config.model_dim,
                config.num_attention_heads,
                vb.pp("self_attention"),
            )?,
            cross_norm: LayerNorm::new(config.model_dim, 1e-5, vb.pp("cross_norm"))?,
            cross_attention: MultiHeadCrossAttention::new(
                config.model_dim,
                config.num_attention_heads,
                vb.pp("cross_attention"),
            )?,
            ff_norm: LayerNorm::new(config.model_dim, 1e-5, vb.pp("ff_norm"))?,
            ff_in: nn::linear(config.model_dim, config.feed_forward_dim, vb.pp("ff_in"))?,
            ff_out: nn::linear(config.feed_forward_dim, config.model_dim, vb.pp("ff_out"))?,
            dropout: Dropout::new(config.dropout),
        })
    }

    pub fn forward_t(
        &self,
        hidden: &Tensor,
        token_mask: &Tensor,
        spectrum_memory: &Tensor,
        spectrum_mask: &Tensor,
        train: bool,
    ) -> Result<Tensor> {
        self.forward_t_with_attention_mode(
            hidden,
            token_mask,
            spectrum_memory,
            spectrum_mask,
            train,
            false,
        )
    }

    pub(crate) fn forward_t_causal(
        &self,
        hidden: &Tensor,
        token_mask: &Tensor,
        spectrum_memory: &Tensor,
        spectrum_mask: &Tensor,
        train: bool,
    ) -> Result<Tensor> {
        self.forward_t_with_attention_mode(
            hidden,
            token_mask,
            spectrum_memory,
            spectrum_mask,
            train,
            true,
        )
    }

    fn forward_t_with_attention_mode(
        &self,
        hidden: &Tensor,
        token_mask: &Tensor,
        spectrum_memory: &Tensor,
        spectrum_mask: &Tensor,
        train: bool,
        causal: bool,
    ) -> Result<Tensor> {
        let normalized = self.self_norm.forward(hidden)?;
        let self_attention = if causal {
            self.self_attention
                .forward_causal(&normalized, token_mask)?
        } else {
            self.self_attention.forward(&normalized, token_mask)?
        };
        let hidden = (hidden + self.dropout.forward_t(&self_attention, train)?)?;

        let normalized = self.cross_norm.forward(&hidden)?;
        let cross_attention =
            self.cross_attention
                .forward(&normalized, spectrum_memory, spectrum_mask)?;
        let hidden = (hidden + self.dropout.forward_t(&cross_attention, train)?)?;

        let normalized = self.ff_norm.forward(&hidden)?;
        let ff = self.ff_in.forward(&normalized)?.relu()?;
        let ff = self.ff_out.forward(&ff)?;
        let hidden = (hidden + self.dropout.forward_t(&ff, train)?)?;

        let (b, l, d) = hidden.dims3()?;
        hidden.broadcast_mul(&token_mask.unsqueeze(2)?.broadcast_as((b, l, d))?)
    }
}
