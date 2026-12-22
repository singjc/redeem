//! Production-facing request/result API for the frozen practical inverse identifier.
//!
//! v0.75.2 does not change identification science. It wraps the byte-equivalent
//! [`FoundationPracticalIdentifier`] core with a serde-friendly catalog,
//! request, response, and batch interface suitable for downstream callers.
//! The scientific candidate pool remains fixed at 256; `top_k` only truncates
//! already-ranked output returned to the caller.

use super::featurize::{Modification, ModificationSite, Peptidoform};
use super::identifier_core::{
    FoundationPracticalIdentifier, FoundationPracticalIdentifierBuildTimings,
    FoundationPracticalIdentifierCandidate, FoundationPracticalIdentifierHit,
    FOUNDATION_PRACTICAL_IDENTIFIER_ARCHITECTURE, FOUNDATION_PRACTICAL_IDENTIFIER_CANDIDATE_POLICY,
    FOUNDATION_PRACTICAL_IDENTIFIER_CANDIDATE_POOL, FOUNDATION_PRACTICAL_IDENTIFIER_SCORE,
};
use super::spectrum::FoundationSpectrum;
use anyhow::{bail, Context, Result};
use redeem_core::mass::precursor_neutral_mass;
use serde::{Deserialize, Serialize};

/// Public serialization/API contract version.
pub const FOUNDATION_PRACTICAL_IDENTIFIER_API_VERSION: u32 = 752;
/// Stable schema identifier embedded in serialized catalogs, requests, and responses.
pub const FOUNDATION_PRACTICAL_IDENTIFIER_API_SCHEMA: &str =
    "redeem.foundation.practical_identifier.v0752";
/// Default number of already-ranked hits returned to callers.
pub const FOUNDATION_PRACTICAL_IDENTIFIER_DEFAULT_TOP_K: usize = 10;

fn default_schema() -> String {
    FOUNDATION_PRACTICAL_IDENTIFIER_API_SCHEMA.to_string()
}

fn default_top_k() -> usize {
    FOUNDATION_PRACTICAL_IDENTIFIER_DEFAULT_TOP_K
}

/// Stable serialized modification-site representation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "site", rename_all = "snake_case", deny_unknown_fields)]
pub enum FoundationPracticalIdentifierModificationSite {
    /// Modification on one zero-based residue index.
    Residue { residue_index: usize },
    /// Modification on the peptide N terminus.
    NTerm,
    /// Modification on the peptide C terminus.
    CTerm,
}

/// Stable serialized modification representation for production catalogs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoundationPracticalIdentifierModification {
    pub location: FoundationPracticalIdentifierModificationSite,
    pub mass_delta: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unimod_id: Option<u32>,
}

/// One serializable peptidoform/charge candidate in a production catalog.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoundationPracticalIdentifierCatalogCandidate {
    pub key: String,
    pub sequence: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modifications: Vec<FoundationPracticalIdentifierModification>,
    pub charge: i32,
}

/// Serializable candidate catalog for constructing the frozen practical identifier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoundationPracticalIdentifierCatalog {
    pub schema: String,
    pub candidates: Vec<FoundationPracticalIdentifierCatalogCandidate>,
}

impl FoundationPracticalIdentifierCatalog {
    /// Construct a catalog using the v0.75.2 schema identifier.
    pub fn new(candidates: Vec<FoundationPracticalIdentifierCatalogCandidate>) -> Self {
        Self {
            schema: default_schema(),
            candidates,
        }
    }

    /// Deserialize one catalog from YAML and validate its schema during service construction.
    pub fn from_yaml_str(input: &str) -> Result<Self> {
        serde_yaml::from_str(input).context("failed to deserialize v0.75.2 identifier catalog YAML")
    }

    /// Serialize one catalog using the stable serde field contract.
    pub fn to_yaml_string(&self) -> Result<String> {
        serde_yaml::to_string(self).context("failed to serialize v0.75.2 identifier catalog YAML")
    }
}

/// One serializable observed centroided product-ion peak.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoundationPracticalIdentifierPeak {
    pub mz: f32,
    pub intensity: f32,
}

/// One production identification request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoundationPracticalIdentifierRequest {
    pub schema: String,
    pub query_id: String,
    pub observed_precursor_mz: f64,
    pub observed_charge: i32,
    pub peaks: Vec<FoundationPracticalIdentifierPeak>,
    /// Number of already-ranked hits to return. This never changes the frozen 256-candidate pool.
    #[serde(default = "default_top_k")]
    pub top_k: usize,
}

impl FoundationPracticalIdentifierRequest {
    /// Deserialize one request from YAML.
    pub fn from_yaml_str(input: &str) -> Result<Self> {
        serde_yaml::from_str(input).context("failed to deserialize v0.75.2 identifier request YAML")
    }

    /// Serialize one request using the stable serde field contract.
    pub fn to_yaml_string(&self) -> Result<String> {
        serde_yaml::to_string(self).context("failed to serialize v0.75.2 identifier request YAML")
    }
}

/// One serializable ranked hit returned by the production API.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoundationPracticalIdentifierResultHit {
    pub rank: usize,
    pub candidate_index: usize,
    pub key: String,
    pub charge: i32,
    pub theoretical_neutral_mass: f64,
    pub absolute_neutral_mass_error: f64,
    pub geometry_score: f64,
}

impl From<FoundationPracticalIdentifierHit> for FoundationPracticalIdentifierResultHit {
    fn from(hit: FoundationPracticalIdentifierHit) -> Self {
        Self {
            rank: hit.rank,
            candidate_index: hit.candidate_index,
            key: hit.key,
            charge: hit.charge,
            theoretical_neutral_mass: hit.theoretical_neutral_mass,
            absolute_neutral_mass_error: hit.absolute_neutral_mass_error,
            geometry_score: hit.geometry_score,
        }
    }
}

/// Stable production response for one spectrum identification request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoundationPracticalIdentifierResponse {
    pub schema: String,
    pub query_id: String,
    pub architecture: String,
    pub score: String,
    pub candidate_policy: String,
    pub candidate_pool: usize,
    pub catalog_fingerprint: String,
    pub catalog_size: usize,
    pub candidates_scored: usize,
    pub observed_precursor_mz: f64,
    pub observed_neutral_mass: f64,
    pub observed_charge: i32,
    pub returned_hits: usize,
    pub hits: Vec<FoundationPracticalIdentifierResultHit>,
}

impl FoundationPracticalIdentifierResponse {
    /// Serialize one response using the stable serde field contract.
    pub fn to_yaml_string(&self) -> Result<String> {
        serde_yaml::to_string(self).context("failed to serialize v0.75.2 identifier response YAML")
    }
}

/// Production wrapper around the frozen, byte-equivalent v0.75.1 core.
#[derive(Debug, Clone)]
pub struct FoundationPracticalIdentifierService {
    identifier: FoundationPracticalIdentifier,
    catalog_fingerprint: String,
    catalog_size: usize,
}

impl FoundationPracticalIdentifierService {
    /// Build a production identifier service directly from catalog YAML.
    pub fn from_catalog_yaml_str(input: &str) -> Result<Self> {
        Self::new(FoundationPracticalIdentifierCatalog::from_yaml_str(input)?)
    }

    /// Build a production identifier service from one serialized-domain catalog.
    pub fn new(catalog: FoundationPracticalIdentifierCatalog) -> Result<Self> {
        if catalog.schema != FOUNDATION_PRACTICAL_IDENTIFIER_API_SCHEMA {
            bail!(
                "v0.75.2 catalog schema mismatch: expected {}, observed {}",
                FOUNDATION_PRACTICAL_IDENTIFIER_API_SCHEMA,
                catalog.schema
            );
        }
        if catalog.candidates.is_empty() {
            bail!("v0.75.2 practical identifier catalog must be non-empty");
        }

        let catalog_fingerprint = fingerprint_catalog(&catalog.candidates);
        let catalog_size = catalog.candidates.len();
        let candidates = catalog
            .candidates
            .into_iter()
            .map(catalog_candidate_into)
            .collect::<Result<Vec<_>>>()?;
        let identifier = FoundationPracticalIdentifier::new(candidates)?;

        Ok(Self {
            identifier,
            catalog_fingerprint,
            catalog_size,
        })
    }

    /// Stable fingerprint of the exact ordered production catalog supplied by the caller.
    pub fn catalog_fingerprint(&self) -> &str {
        &self.catalog_fingerprint
    }

    /// Number of peptidoform/charge candidates in the service.
    pub fn catalog_size(&self) -> usize {
        self.catalog_size
    }

    /// Build-time index/geometry timings from the frozen v0.75.1 core.
    pub fn build_timings(&self) -> FoundationPracticalIdentifierBuildTimings {
        self.identifier.build_timings()
    }

    /// Identify one spectrum using the frozen v0.75.1 ranking semantics.
    pub fn identify(
        &self,
        request: &FoundationPracticalIdentifierRequest,
    ) -> Result<FoundationPracticalIdentifierResponse> {
        validate_request(request)?;

        let spectrum = FoundationSpectrum::from_pairs(
            request.peaks.iter().map(|peak| (peak.mz, peak.intensity)),
        );
        let observed_neutral_mass =
            precursor_neutral_mass(request.observed_precursor_mz, request.observed_charge)
                .map_err(anyhow::Error::msg)?;

        let mut core_hits = self.identifier.identify_precursor_mz(
            request.observed_charge,
            request.observed_precursor_mz,
            &spectrum,
        )?;
        let candidates_scored = core_hits.len();
        core_hits.truncate(request.top_k);
        let hits = core_hits
            .into_iter()
            .map(FoundationPracticalIdentifierResultHit::from)
            .collect::<Vec<_>>();

        Ok(FoundationPracticalIdentifierResponse {
            schema: default_schema(),
            query_id: request.query_id.clone(),
            architecture: FOUNDATION_PRACTICAL_IDENTIFIER_ARCHITECTURE.to_string(),
            score: FOUNDATION_PRACTICAL_IDENTIFIER_SCORE.to_string(),
            candidate_policy: FOUNDATION_PRACTICAL_IDENTIFIER_CANDIDATE_POLICY.to_string(),
            candidate_pool: FOUNDATION_PRACTICAL_IDENTIFIER_CANDIDATE_POOL,
            catalog_fingerprint: self.catalog_fingerprint.clone(),
            catalog_size: self.catalog_size,
            candidates_scored,
            observed_precursor_mz: request.observed_precursor_mz,
            observed_neutral_mass,
            observed_charge: request.observed_charge,
            returned_hits: hits.len(),
            hits,
        })
    }

    /// Identify one YAML request and return one YAML response.
    pub fn identify_yaml_str(&self, input: &str) -> Result<String> {
        let request = FoundationPracticalIdentifierRequest::from_yaml_str(input)?;
        self.identify(&request)?.to_yaml_string()
    }

    /// Identify several requests in caller-provided order, failing closed on the first invalid item.
    pub fn identify_many(
        &self,
        requests: &[FoundationPracticalIdentifierRequest],
    ) -> Result<Vec<FoundationPracticalIdentifierResponse>> {
        requests
            .iter()
            .map(|request| self.identify(request))
            .collect()
    }
}

fn catalog_candidate_into(
    candidate: FoundationPracticalIdentifierCatalogCandidate,
) -> Result<FoundationPracticalIdentifierCandidate> {
    if candidate.key.trim().is_empty() {
        bail!("v0.75.2 candidate key must be non-empty");
    }
    if candidate.sequence.is_empty() {
        bail!("v0.75.2 candidate sequence must be non-empty");
    }
    if candidate.charge <= 0 {
        bail!("v0.75.2 candidate charge must be positive");
    }

    let residue_count = candidate.sequence.chars().count();
    let mut modifications = Vec::with_capacity(candidate.modifications.len());
    for modification in candidate.modifications {
        if !modification.mass_delta.is_finite() {
            bail!("v0.75.2 modification mass_delta must be finite");
        }
        let (site, residue_index) = match modification.location {
            FoundationPracticalIdentifierModificationSite::Residue { residue_index } => {
                if residue_index >= residue_count {
                    bail!(
                        "v0.75.2 residue modification index {} is outside sequence length {}",
                        residue_index,
                        residue_count
                    );
                }
                (ModificationSite::Residue(residue_index), residue_index)
            }
            FoundationPracticalIdentifierModificationSite::NTerm => (ModificationSite::NTerm, 0),
            FoundationPracticalIdentifierModificationSite::CTerm => {
                (ModificationSite::CTerm, residue_count - 1)
            }
        };
        let internal = match modification.unimod_id {
            Some(unimod_id) => {
                Modification::unimod(site, residue_index, unimod_id, modification.mass_delta)
            }
            None => Modification::mass_delta_at_site(site, residue_index, modification.mass_delta),
        };
        modifications.push(internal);
    }

    Ok(FoundationPracticalIdentifierCandidate::new(
        candidate.key,
        Peptidoform {
            sequence: candidate.sequence,
            modifications,
        },
        candidate.charge,
    ))
}

fn validate_request(request: &FoundationPracticalIdentifierRequest) -> Result<()> {
    if request.schema != FOUNDATION_PRACTICAL_IDENTIFIER_API_SCHEMA {
        bail!(
            "v0.75.2 request schema mismatch: expected {}, observed {}",
            FOUNDATION_PRACTICAL_IDENTIFIER_API_SCHEMA,
            request.schema
        );
    }
    if request.query_id.trim().is_empty() {
        bail!("v0.75.2 query_id must be non-empty");
    }
    if request.observed_charge <= 0 {
        bail!("v0.75.2 observed precursor charge must be positive");
    }
    if !(request.observed_precursor_mz.is_finite() && request.observed_precursor_mz > 0.0) {
        bail!("v0.75.2 observed precursor m/z must be positive and finite");
    }
    if !(1..=FOUNDATION_PRACTICAL_IDENTIFIER_CANDIDATE_POOL).contains(&request.top_k) {
        bail!(
            "v0.75.2 top_k must be in 1..={} and only truncates ranked output",
            FOUNDATION_PRACTICAL_IDENTIFIER_CANDIDATE_POOL
        );
    }
    if !request.peaks.iter().any(|peak| {
        peak.mz.is_finite() && peak.mz > 0.0 && peak.intensity.is_finite() && peak.intensity > 0.0
    }) {
        bail!("v0.75.2 request must contain at least one finite positive spectrum peak");
    }
    Ok(())
}

fn fingerprint_catalog(candidates: &[FoundationPracticalIdentifierCatalogCandidate]) -> String {
    let mut hash = 0xcbf29ce484222325u64;
    fn feed(hash: &mut u64, bytes: &[u8]) {
        for &byte in bytes {
            *hash ^= u64::from(byte);
            *hash = hash.wrapping_mul(0x00000100000001b3);
        }
    }

    feed(
        &mut hash,
        FOUNDATION_PRACTICAL_IDENTIFIER_API_SCHEMA.as_bytes(),
    );
    for candidate in candidates {
        feed(&mut hash, &[0xff]);
        feed(&mut hash, candidate.key.as_bytes());
        feed(&mut hash, &[0xfe]);
        feed(&mut hash, candidate.sequence.as_bytes());
        feed(&mut hash, &candidate.charge.to_le_bytes());
        feed(
            &mut hash,
            &(candidate.modifications.len() as u64).to_le_bytes(),
        );
        for modification in &candidate.modifications {
            match modification.location {
                FoundationPracticalIdentifierModificationSite::Residue { residue_index } => {
                    feed(&mut hash, &[0]);
                    feed(&mut hash, &(residue_index as u64).to_le_bytes());
                }
                FoundationPracticalIdentifierModificationSite::NTerm => {
                    feed(&mut hash, &[1]);
                }
                FoundationPracticalIdentifierModificationSite::CTerm => {
                    feed(&mut hash, &[2]);
                }
            }
            feed(&mut hash, &modification.mass_delta.to_bits().to_le_bytes());
            match modification.unimod_id {
                Some(unimod_id) => {
                    feed(&mut hash, &[1]);
                    feed(&mut hash, &unimod_id.to_le_bytes());
                }
                None => feed(&mut hash, &[0]),
            }
        }
    }
    format!("fnv1a64:{hash:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foundation_fragment_cleavage_geometry;
    use redeem_core::mass::peptidoform_neutral_mass;

    fn synthetic_catalog() -> FoundationPracticalIdentifierCatalog {
        FoundationPracticalIdentifierCatalog::new(vec![
            FoundationPracticalIdentifierCatalogCandidate {
                key: "PEPTIDE|z2".into(),
                sequence: "PEPTIDE".into(),
                modifications: Vec::new(),
                charge: 2,
            },
            FoundationPracticalIdentifierCatalogCandidate {
                key: "PEPTIDK|z2".into(),
                sequence: "PEPTIDK".into(),
                modifications: Vec::new(),
                charge: 2,
            },
            FoundationPracticalIdentifierCatalogCandidate {
                key: "PEPTIDE|z3".into(),
                sequence: "PEPTIDE".into(),
                modifications: Vec::new(),
                charge: 3,
            },
        ])
    }

    fn synthetic_request(top_k: usize) -> FoundationPracticalIdentifierRequest {
        let peptidoform = Peptidoform::unmodified("PEPTIDE");
        let geometry = foundation_fragment_cleavage_geometry(&peptidoform).unwrap();
        let neutral_mass = peptidoform_neutral_mass(&peptidoform).unwrap();
        let proton = 1.007_276_466_77f64;
        let precursor_mz = (neutral_mass + 2.0 * proton) / 2.0;
        FoundationPracticalIdentifierRequest {
            schema: default_schema(),
            query_id: "query-1".into(),
            observed_precursor_mz: precursor_mz,
            observed_charge: 2,
            peaks: geometry
                .iter()
                .flat_map(|row| row.core_mz)
                .map(|mz| FoundationPracticalIdentifierPeak {
                    mz: mz as f32,
                    intensity: 1.0,
                })
                .collect(),
            top_k,
        }
    }

    #[test]
    fn production_wrapper_preserves_frozen_core_ranking() {
        let catalog = synthetic_catalog();
        let internal_candidates = catalog
            .candidates
            .clone()
            .into_iter()
            .map(catalog_candidate_into)
            .collect::<Result<Vec<_>>>()
            .unwrap();
        let core = FoundationPracticalIdentifier::new(internal_candidates).unwrap();
        let service = FoundationPracticalIdentifierService::new(catalog).unwrap();
        let request = synthetic_request(2);
        let spectrum = FoundationSpectrum::from_pairs(
            request.peaks.iter().map(|peak| (peak.mz, peak.intensity)),
        );
        let core_hits = core
            .identify_precursor_mz(
                request.observed_charge,
                request.observed_precursor_mz,
                &spectrum,
            )
            .unwrap();
        let response = service.identify(&request).unwrap();

        assert_eq!(response.candidate_pool, 256);
        assert_eq!(response.candidates_scored, core_hits.len());
        assert_eq!(response.hits.len(), 2);
        for (public_hit, core_hit) in response.hits.iter().zip(core_hits.iter()) {
            assert_eq!(public_hit.rank, core_hit.rank);
            assert_eq!(public_hit.candidate_index, core_hit.candidate_index);
            assert_eq!(public_hit.key, core_hit.key);
            assert_eq!(public_hit.charge, core_hit.charge);
            assert_eq!(
                public_hit.theoretical_neutral_mass,
                core_hit.theoretical_neutral_mass
            );
            assert_eq!(
                public_hit.absolute_neutral_mass_error,
                core_hit.absolute_neutral_mass_error
            );
            assert_eq!(public_hit.geometry_score, core_hit.geometry_score);
        }
    }

    #[test]
    fn top_k_only_truncates_already_ranked_output() {
        let service = FoundationPracticalIdentifierService::new(synthetic_catalog()).unwrap();
        let top1 = service.identify(&synthetic_request(1)).unwrap();
        let top2 = service.identify(&synthetic_request(2)).unwrap();
        assert_eq!(top1.candidate_pool, 256);
        assert_eq!(top2.candidate_pool, 256);
        assert_eq!(top1.candidates_scored, top2.candidates_scored);
        assert_eq!(top1.hits.as_slice(), &top2.hits[..1]);
    }

    #[test]
    fn yaml_contract_round_trips_catalog_and_request() {
        let catalog = synthetic_catalog();
        let catalog_yaml = catalog.to_yaml_string().unwrap();
        let round_trip_catalog =
            FoundationPracticalIdentifierCatalog::from_yaml_str(&catalog_yaml).unwrap();
        assert_eq!(round_trip_catalog, catalog);

        let request = synthetic_request(10);
        let request_yaml = request.to_yaml_string().unwrap();
        let round_trip_request =
            FoundationPracticalIdentifierRequest::from_yaml_str(&request_yaml).unwrap();
        assert_eq!(round_trip_request, request);

        let service =
            FoundationPracticalIdentifierService::from_catalog_yaml_str(&catalog_yaml).unwrap();
        let response_yaml = service.identify_yaml_str(&request_yaml).unwrap();
        let response: FoundationPracticalIdentifierResponse =
            serde_yaml::from_str(&response_yaml).unwrap();
        assert_eq!(response.schema, FOUNDATION_PRACTICAL_IDENTIFIER_API_SCHEMA);
        assert_eq!(response.query_id, request.query_id);
        assert!(!response.hits.is_empty());
    }

    #[test]
    fn catalog_fingerprint_is_deterministic_and_order_sensitive() {
        let catalog = synthetic_catalog();
        let service_a = FoundationPracticalIdentifierService::new(catalog.clone()).unwrap();
        let service_b = FoundationPracticalIdentifierService::new(catalog.clone()).unwrap();
        assert_eq!(
            service_a.catalog_fingerprint(),
            service_b.catalog_fingerprint()
        );

        let mut reordered = catalog;
        reordered.candidates.swap(0, 1);
        let service_c = FoundationPracticalIdentifierService::new(reordered).unwrap();
        assert_ne!(
            service_a.catalog_fingerprint(),
            service_c.catalog_fingerprint()
        );
    }

    #[test]
    fn request_and_catalog_validation_fail_closed() {
        let missing_schema = "candidates: []\n";
        assert!(FoundationPracticalIdentifierCatalog::from_yaml_str(missing_schema).is_err());

        let mut wrong_schema = synthetic_catalog();
        wrong_schema.schema = "wrong.schema".into();
        assert!(FoundationPracticalIdentifierService::new(wrong_schema).is_err());

        let service = FoundationPracticalIdentifierService::new(synthetic_catalog()).unwrap();
        let mut zero_top_k = synthetic_request(1);
        zero_top_k.top_k = 0;
        assert!(service.identify(&zero_top_k).is_err());

        let mut oversized_top_k = synthetic_request(1);
        oversized_top_k.top_k = 257;
        assert!(service.identify(&oversized_top_k).is_err());
    }

    #[test]
    fn identify_many_preserves_request_order() {
        let service = FoundationPracticalIdentifierService::new(synthetic_catalog()).unwrap();
        let mut first = synthetic_request(1);
        first.query_id = "first".into();
        let mut second = synthetic_request(1);
        second.query_id = "second".into();
        let responses = service.identify_many(&[first, second]).unwrap();
        assert_eq!(responses.len(), 2);
        assert_eq!(responses[0].query_id, "first");
        assert_eq!(responses[1].query_id, "second");
    }
}
