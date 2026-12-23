# redeem-io

Tabular input readers shared by the ReDeeM command-line tools: Percolator PIN files,
case- and separator-insensitive header lookup, and MS2 spectral-library and
transition-table parsing. It depends only on `anyhow`, `csv` and `serde_json`.

## Contents

| Module | Key items |
|--------|-----------|
| `pin` | `read_pin_tsv`, `read_pin_tsv_with_config`, `PinReaderConfig`, `PinData` |
| `headers` | `find_header` (alias list, exact match before substring match), `normalize_header_name` |
| `library` | `parse_ms2_matrix`, `has_ms2_transition_columns`, `read_ms2_transition_records`, `TransitionPrecursor` |

`read_pin_tsv` skips the `DefaultDirection` row and, by default, excludes identifier
columns and previous scores (`d_score`, `spectrum_q`) from the feature matrix.
`PinData.features` is a row-major `Vec<f32>` with `n_features` columns.

`read_ms2_transition_records` groups transition rows by `(modified sequence, charge)`
and fills an `[series][8]` intensity matrix with b1+, b2+, y1+, y2+ in columns 0 to 3.

## Features

None.

## Usage

```rust,ignore
use redeem_io::library::{has_ms2_transition_columns, read_ms2_transition_records};
use redeem_io::pin::{read_pin_tsv_with_config, PinReaderConfig};

let config = PinReaderConfig {
    feature_columns: Some(vec!["Xcorr".into(), "deltCn".into()]),
    ..PinReaderConfig::default()
};
let pin = read_pin_tsv_with_config("psms.pin", &config)?;
println!("{} PSMs x {} features", pin.labels.len(), pin.n_features);

let mut reader = csv::ReaderBuilder::new()
    .delimiter(b'\t')
    .from_path("library.tsv")?;
let headers = reader.headers()?.clone();
if has_ms2_transition_columns(&headers) {
    let precursors = read_ms2_transition_records(&mut reader, &headers, Some(25), None)?;
    println!("{} precursors", precursors.len());
}
```

## Related crates

- `redeem-cli`: `redeem classifiers score` reads PIN files with `read_pin_tsv`, and
  `redeem properties train` loads training libraries through the `library` and
  `headers` helpers.
- `redeem-scoring`: consumes the feature matrix and labels read here, but does not
  depend on this crate.
