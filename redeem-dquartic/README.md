# redeem-dquartic

Diffusion-based deconvolution of DIA MS/MS data (successor of
[dquartic](https://github.com/Roestlab/diffusion-deconvolution-dia-msms-data)).

Phase 1: data. `dquartic-extract` converts a raw DIA run (mzML(.gz), Thermo `.raw`, Bruker
`.d`, SCIEX `.wiff`, via the [andes](https://github.com/bigbio/andes) readers) into a
run-level trace store: one zstd Parquet row per scan, peaks snapped to run-level m/z tracks,
isolated single-scan noise dropped, intensities as u16 log codes. The store is written once
per run, so its size does not grow with the number of precursors queried.

Model inputs are assembled from the store on the fly (`window` module), on a time grid of `T`
consecutive cycles of the precursor's own window, with MS1 summed into the same cycles:

- `window::extract`: the precursor as acquired (input for inference).
- `window::pair`: narrow-to-wide training pair. `merge` adjacent narrow windows (e.g. Astral
  2 Th) are summed into one virtual wide window; the target is, for every MS2 (track, cycle),
  the share of signal from the narrow window(s) isolating the precursor.
- `batch::collate`: pads samples into candle tensors (`[B, N, T]` MS2, target, MS1, masks).

Pairs are cheap to build (~900 samples/s at merge 8 on 32 cores, incl. collation), so the
training loop builds them per batch instead of storing them.

```bash
dquartic extract --raw run.raw --out run.parquet [--ppm 20] [--min-points 2]
dquartic pairs --store run.parquet --queries queries.tsv [--merge 8] [--scans 32] \
    [--max-tracks 2048]   # target statistics + loader throughput; --merge 0 = as acquired
```

`queries.tsv` needs the columns `precursor_id`, `mz`, `charge` and `rt` (seconds). Opening a
`.raw` needs the .NET 8 runtime (`DOTNET_ROOT`).

The store layout is documented in [`src/extract.rs`](src/extract.rs).
`scripts/inspect_traces.py` prints per-column sizes and assembles one window in numpy.
`scripts/codon_*.sbatch` build, run and sweep the extraction on Codon.
