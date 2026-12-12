# redeem-dquartic

Diffusion-based deconvolution of DIA MS/MS data (successor of
[dquartic](https://github.com/Roestlab/diffusion-deconvolution-dia-msms-data)).

Phase 1: data. `dquartic-extract` converts a raw DIA run (mzML(.gz), Thermo `.raw`, Bruker
`.d`, SCIEX `.wiff`, via the [andes](https://github.com/bigbio/andes) readers) into a
run-level trace store: one zstd Parquet row per scan, peaks snapped to run-level m/z tracks,
isolated single-scan noise dropped, intensities as u16 log codes. The store is written once
per run, so its size does not grow with the number of precursors queried.

Model inputs are assembled from the store on the fly: `extract::extract(&run, &query, &params)`
returns, for one precursor (m/z, charge, RT), dense `[track, scan]` matrices for the MS1 tracks
in the co-isolated m/z range and the MS2 tracks of every covering DIA window.

```bash
dquartic-extract --raw run.raw --out run.parquet [--ppm 20] [--min-points 2] \
    [--queries queries.tsv --scans 32]   # optional: time window assembly
```

`queries.tsv` needs the columns `precursor_id`, `mz`, `charge` and `rt` (seconds). Opening a
`.raw` needs the .NET 8 runtime (`DOTNET_ROOT`).

The store layout is documented in [`src/extract.rs`](src/extract.rs).
`scripts/inspect_traces.py` prints per-column sizes and assembles one window in numpy.
`scripts/codon_*.sbatch` build, run and sweep the extraction on Codon.
