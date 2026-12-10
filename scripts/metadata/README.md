# Structured acquisition metadata

Tools that replace free-text instrument labels in the foundation corpus with structured,
evidence-backed acquisition context taken from the datasets themselves.

## Files

| file | purpose |
|---|---|
| `instrument_ontology.tsv` | Curated instrument table keyed by PSI-MS CV model terms (MS:1000031 subtree, psi-ms.obo 4.2.21): vendor, series, default MS2 analyzer, default activation, built-in ion mobility, name aliases. |
| `acquisition_metadata.py` | `resolve` (name canonicalization), `survey` (per raw file metadata from a PRIDE benchmark tree), `export` (training sidecar + instrument-context vocabulary). |
| `source_overrides.tsv` | Curated per-source overrides for corpus sources without dataset metadata. Only rows backed by evidence in the source. |
| `test_acquisition_metadata.py` | `python3 -m unittest test_acquisition_metadata` |

## Evidence order (`survey`)

Per raw file, strongest first:

1. SDRF (`comment[instrument]`, `comment[dissociation method]`, `comment[collision energy]`,
   `comment[ms2 mass analyzer]`, `comment[proteomics data acquisition method]`, FAIMS columns).
   An SDRF that assigns one instrument to every run while PRIDE lists several models is treated
   as suspect and raw-file-name evidence may override it.
2. Derived training tables (`derived/training_precursors.tsv.gz`, `training_fragments.tsv.gz`):
   per-row `instrument`, `fragmentation`, `nce`, `acquisition`, aggregated per raw file.
3. Raw file name tokens (`EXQ1`, `QE_HFX`, `Lumos`, `Elite`, `Velos`, `Exploris`/`EXPL`, `Astral`,
   `TIMS01`, `_7600_`, ...). Accepted when consistent with the PRIDE project instruments, or when
   a distinctive token names a different instrument line than a project-level label copied onto
   every row (reanalysis projects).
4. PRIDE project metadata (`metadata.json` instruments, protocol text for NCE/activation/FAIMS).
5. Ontology defaults for the resolved model or series.

Physics rules applied after resolution: engine `HCD`/`CID` labels on TOF instruments become
`beam_cid`; `CID` on Orbitrap-only lines (Q Exactive, Exploris, Astral) becomes `hcd`; `CID` on
Thermo ion-trap hybrids becomes `resonance_cid`.

A raw file seen in several accessions (reanalyses) takes instrument fields from the most
confident row and activation from the most confident non-default row.

## Training sidecar (`export`)

```
acquisition_metadata.py export --survey SURVEY_DIR --corpus prepared_run.yaml \
  --source-overrides source_overrides.tsv --out EXPORT_DIR
```

Outputs:

- `acquisition_context.tsv`: `key`, `context_key`, structured fields, `nce` (mean of stepped NCE,
  NCE units only), `nce_stepped`, `collision_energy_ev`. Keys are run keys (lowercase raw file
  stem), `source:<corpus source id>`, lowercase accessions, and `label:<lowercase instrument label>`.
- `instrument_context_vocab.tsv`: fixed context vocabulary. One id per
  `(instrument level, activation, FAIMS)` with component ids (model, series, vendor, analyzer,
  mobility, activation, FAIMS) and a one-step coarser `parent_id`
  (model -> `series:` -> `vendor:` -> `unknown`). Id 0 is `unknown`.
- `acquisition_vocab.json`, `source_context_audit.tsv`, `key_collisions.tsv`, `export_report.json`.

Context keys look like `Q Exactive HF|hcd`, `series:timstof|beam_cid`, `Orbitrap Fusion Lumos|ethcd|faims`.
A plain model name (`Q Exactive HF`) is also a valid key.

## Using it in training

Corpus YAML (`train_data`, e.g. `prepared_run.yaml`):

```yaml
corpus:
  acquisition_context:
    table: EXPORT_DIR/acquisition_context.tsv
    vocabulary: EXPORT_DIR/instrument_context_vocab.tsv
    fill_missing_nce: true
```

Training JSON (`foundation` block):

```json
"corruption": {
  "instrument_coarsen_probability": 0.15,
  "instrument_unknown_probability": 0.05
}
```

`instrument_coarsen_probability` walks one step up the parent chain with that probability,
repeated geometrically; `instrument_unknown_probability` drops to `unknown`. Both apply to
training views only. With `acquisition_context` set, the model's `instrument_vocab_size` and
factorization come from the vocabulary file.

The loader resolves every record by run key, then `source:<id>`, then accession, then instrument
label; the model embeds the context with a factorized table (per-component embeddings plus a
zero-initialized per-context residual) that is folded back into one plain table for ONNX export.
