# redeem-dquartic

Diffusion-based deconvolution of DIA MS/MS data (successor of
[dquartic](https://github.com/Roestlab/diffusion-deconvolution-dia-msms-data)).

Phase 1: precursor-centred trace extraction. `dquartic-extract` reads a raw DIA run
(mzML(.gz), Thermo `.raw`, Bruker `.d`, SCIEX `.wiff`, via the
[andes](https://github.com/bigbio/andes) readers) and writes, for each query precursor, the
MS1 and MS2 m/z tracks around its RT into one zstd Parquet row.

```bash
dquartic-extract --raw run.raw --queries queries.tsv --out run.parquet \
    [--scans 32] [--ppm 20] [--min-points 3]
```

`queries.tsv` needs the columns `precursor_id`, `mz`, `charge` and `rt` (seconds). Opening
a `.raw` needs the .NET 8 runtime (`DOTNET_ROOT`).

The column layout and the u16 log intensity encoding are documented in
[`src/extract.rs`](src/extract.rs). `scripts/inspect_traces.py` prints per-column sizes and
decodes one row with pyarrow. `scripts/codon_*.sbatch` build and run the extraction on Codon.
