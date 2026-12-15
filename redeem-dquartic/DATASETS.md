# dquartic training data

Survey of DIA data on Codon (2026-12-14), plus public sets worth downloading. Space: `/gpfs`
(`/nfs/research/juan`) has 35 TB free, `/hps/nobackup/juan` 26 TB. A store is 0.03 to 1.7 GB
per run (3 to 4 B/peak), so the corpus cost is the raw downloads, not the stores.

How the list was built (re-runnable):

- `runs/raw_inventory.tsv`: every raw/wiff/mzML/.d over 100 MB under `/nfs/research/juan/singj`
  and `/hps/nobackup/juan` (13,446 files).
- `scripts/survey_raw.py`: per accession, files, size, formats, PRIDE title/instruments, DIA hint
  (`runs/dataset_survey.tsv`, 96 accessions).
- `scripts/corpus_manifest.py N`: up to N runs per group, with role and instrument-context key
  (the foundation vocabulary, `Model|activation`).
- `scripts/codon_corpus_extract.sbatch` (array): stores in `runs/corpus/`.
- `scripts/store_windows.py`: window count, width and cycle time per store
  (`runs/corpus/windows.tsv`). Two groups were dropped after this: PXD043658 is DDA (90k
  "windows"), PXD038947 is hybrid targeted/DIA.
- `scripts/codon_queries.sbatch` (array) + `scripts/sage_queries.py`: training queries for 2 Th
  runs from a Sage `wide_window` search (1% spectrum q).

## Narrow-window runs (labels from narrow-to-wide pairs)

All Orbitrap Astral, 2 Th, 300 windows (D7: 250). Stores extracted, 3 runs per group.

| group | source | sample | gradient / load | queries |
|---|---|---|---|---|
| proteobench_astral | ProteoBench entrapment (training set so far) | human | 15 min, 50 ng | OpenDIA |
| pxd046285_2th | PXD046285 (Olsen lab) | HEK | 60 min, 100 ng | Sage |
| ci_astral_2th_mixed | ci-benchmark (Olsen lab, OLEP08) | human/yeast/E. coli | 30 min, 200 ng | Sage |
| pb_d4_astral_hek | pridebench D4 = PXD046283 (OLEP03, same study as PXD046285) | HEK | 60 min, 100/300/1000 ng | Sage |
| pb_d5_mkh | pridebench D5 | unknown (HYE FASTA) | 0.55 s cycle | Sage |
| pb_d7_astral_proteobench | pridebench D7, ProteoBench optimised | HYE conditions A/B/C | 15 min, 50 ng | Sage |

## Real wide-window runs (overlay pretraining, zero-shot evaluation)

| group | instrument | windows | width (Th) | cycle (s) |
|---|---|---|---|---|
| pxd046285_8th | Orbitrap Astral | 75 | 8 | 1.0 |
| pb_d2_orbitrap_aif | Q Exactive HF (PXD028735) | 151 | 8 | 2.9 |
| ci_exploris_mixed | Orbitrap Exploris 480 | 49 | 14.7 | 2.2 |
| pxd048538_qehf_dia | Q Exactive HF | 60 | 10 | 2.6 |
| pxd014525_qe_phos | Q Exactive (phospho) | 48 | 15 | 2.1 |
| pxd013658_qehfx | Q Exactive HF-X | 45 | 10.5-517 (variable) | 3.6 |
| pxd052856_qe | Q Exactive | 37 | 17-437 (variable) | 3.6 |
| ipf_u2os_qe_phos | Q Exactive HF (phospho) | 40 | 12-524 (variable) | 3.2 |
| pxd022992 / pxd058009 lumos | Orbitrap Fusion Lumos (phospho) | 40 | 15 | 2.2-3.2 |
| pxd023038_fusion_dia | Orbitrap Fusion | 25 | 24 | 1.8 |
| pxd004701_swath_pct | TripleTOF 5600 (SWATH, 1,216 runs on disk) | 66 | 7-107 (variable) | 2.2-2.9 |
| ipf_synth_ttof | TripleTOF 5600 | 64 | 6-91 (variable) | 3.6 |
| lfqbench_ttof6600 | TripleTOF 6600 (PXD002952) | 32 | 25-26 | 3.6 |
| pb_d10_zenotof | ZenoTOF 7600 | 100 | 6-50 (variable) | 3.3 |
| ci_diapasef | timsTOF Pro diaPASEF | 32 | 26 | 1.8 |
| pb_d8_diapasef_hela | timsTOF Pro diaPASEF (mzML) | 24 | 25 | 1.0 |
| pb_d6_timstof_lowinput | timsTOF (low input, 0.75-15 ng) | 33 | 25 | 1.0 |

diaPASEF stores collapse ion mobility (m/z x RT only); a mobility axis would be a later addition.

Also on disk, not yet used: PXD063370 (660 timsTOF Pro/QE HF .d, spatial proteome),
MSV000098940 (timsTOF SCP single-cell, 6.8 TB zipped), PXD028735 other platforms (Synapt,
TripleTOF 6600, timsTOF), and about 60 DDA accessions (useful for paired DDA/DIA and for the
foundation model, not for dquartic labels directly).

## Worth downloading (public, narrow or paired)

| accession | content | raw size |
|---|---|---|
| PXD046285 (rest) | 2/4/8/16 Th x 10/25/100 ng, HEK 60 min: real wide windows of the same sample as 2 Th, so narrow-to-wide labels can be checked against real wide acquisitions | 220 GB (21 GB on disk) |
| PXD046453 | Astral 2 Th DIA (9) + DDA (12), HEK: paired DDA/DIA | 157 GB |
| PXD046283 | Astral 2 Th dilution series + gradients, HEK | 304 GB |
| PXD046386 | Astral 3 Th, 318 yeast KO runs (new organism, 2.5 ms) | 407 GB |
| PXD049028 | Astral "one hour human proteome" DIA | 334 GB |
| PXD046357 | Astral 20 Th single cell (low-input wide windows) | 11 GB |

Plus synthetic labels from TimSim for timsTOF (no public narrow-window diaPASEF).

## Held-out policy

Hold out whole datasets, not runs: PXD046285 stays the unseen-dataset benchmark (2 Th for
cosine, 8 Th for Sage IDs), together with pb_d4 (PXD046283, the same study and lab). Report
zero-shot and 500-step fine-tuning on it for every model.

## Long pretrain

Queries for every wide store come from a Sage `wide_window` search (`codon_queries.sbatch` on
`runs/corpus/wide_queries.list`: Thermo .raw via TRFP, TOF mzML and Bruker .d directly, 20/40 ppm
for TOF). Their precursors not already in `union.library.parquet` go into `wide.library.parquet`
(`OUT=wide EXCLUDE=runs/corpus/union.queries.tsv codon_corpus_library.sbatch`).
`codon_pretrain.sbatch` (one H200, up to 5 days; the GPU partition allows 30) then trains on every
store with queries, resolved at job start by `pretrain_args.py`, each with its instrument key;
wide stores get overlay labels (`--wide-overlay 180`) and only narrow stores are validated.
