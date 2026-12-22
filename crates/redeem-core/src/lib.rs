//! Model-independent building blocks shared by every ReDeeM crate: peptidoform
//! types, molecular chemistry, monoisotopic masses, modified-sequence parsing,
//! and the multi-property prediction API. No tensor or ML dependencies.

pub mod chemistry;
pub mod mass;
pub mod peptide;
pub mod predict;

pub use peptide::{
    exact_graph_modification_for, parse_modified_peptide, FoundationModification,
    FoundationModificationSite, PeptidoformInput,
};
pub use predict::{PredictionInput, PredictionModel, PredictionModification, PredictionOutput};
