# redeem-io

Tabular input readers shared by the ReDeeM command-line tools: case- and
separator-insensitive header lookup, and MS2 spectral-library and transition-table
parsing. It depends only on `anyhow`, `csv` and `serde_json`. PIN files are read by
`redeem-scoring`.

## Contents

| Module | Key items |
|--------|-----------|
| `headers` | `find_header` (alias list, exact match before substring match), `normalize_header_name` |
| `library` | `parse_ms2_matrix`, `has_ms2_transition_columns`, `read_ms2_transition_records`, `TransitionPrecursor` |

`read_ms2_transition_records` groups transition rows by `(modified sequence, charge)`
and fills an `[series][8]` intensity matrix with b1+, b2+, y1+, y2+ in columns 0 to 3.

## Features

None.

## Usage

```rust,ignore
use redeem_io::library::{has_ms2_transition_columns, read_ms2_transition_records};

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

- `redeem-cli`: `redeem properties train` loads training libraries through the
  `library` and `headers` helpers.
- `redeem-scoring`: has its own streaming PIN reader, which is tied to the engine's
  memory budget and spill store, and does not depend on this crate.
