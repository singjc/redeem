# redeem-core

Model-independent building blocks shared by every ReDeeM crate: peptidoform types,
modified-sequence parsing, residue chemistry, monoisotopic masses, CCS/ion-mobility
conversion and the multi-property prediction API. It has no tensor or ML dependencies
(only `anyhow` and `serde`).

## Contents

| Module | Key items |
|--------|-----------|
| `peptide` | `Peptidoform`, `Modification`, `ModificationSite`, `parse_modified_peptide`, `exact_graph_modification_for` |
| `chemistry` | `ElementalComposition`, `ResidueChemicalGraph`, `AtomNode`, `BondEdge`, `residue_graph`, `common_unimod_definition`, `ExactGraphModification`, `ATOM_FEATURE_DIM` |
| `mass` | `PROTON_MASS_DA`, `WATER_MASS_DA`, `residue_mass`, `peptidoform_neutral_mass`, `precursor_mz`, `precursor_neutral_mass`, `precursor_mass_consistent`, `ccs_to_mobility_bruker`, `ion_mobility_to_ccs_bruker` |
| `predict` | `PredictionInput`, `PredictionModification`, `PredictionOutput`, the `PredictionModel` trait |

The most used items are re-exported at the crate root.

`parse_modified_peptide` accepts mass-shift annotations such as `M[+15.9949]` and
`C(+57.0215)`, common `UniMod:<id>` annotations and flanking-residue notation such as
`K.PEPTIDE.R`. Unknown named modifications return an error.

## Features

None.

## Usage

```rust,ignore
use redeem_core::mass::{ccs_to_mobility_bruker, precursor_mz};
use redeem_core::{parse_modified_peptide, ModificationSite, PredictionInput};

let peptide = parse_modified_peptide("PEPTM[+15.9949]IDEK")?;
assert_eq!(peptide.sequence, "PEPTMIDEK");
assert_eq!(peptide.modifications[0].site, ModificationSite::Residue(4));

let mz = precursor_mz(&peptide, 2).map_err(anyhow::Error::msg)?;
let mobility = ccs_to_mobility_bruker(450.0, 2.0, mz);

// Model-agnostic request consumed by any `PredictionModel` backend.
let mut request = PredictionInput::unmodified("PEPTIDEK");
request.charge = Some(2);
request.nce = Some(25.0);
request.instrument_name = Some("timsTOF".into());
```

`PredictionModel::predict_batch(&[PredictionInput]) -> Result<Vec<PredictionOutput>>`
is the shared inference contract. `PredictionOutput` carries optional `rt`, `ccs` and
`ms2` (`[cleavage][channel]` intensities).

## Related crates

- `redeem-peptdeep`: `PropertyModel` implements `PredictionModel`.
- `redeem-foundation`: the foundation `Model` implements `PredictionModel`.
- `redeem-foundation-featurizer`: turns a `Peptidoform` into graph tensors.
- `redeem-dquartic`, `redeem-properties`, `redeem-properties-py`: also depend on this crate.
