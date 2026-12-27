# Changelog

All notable changes to this project will be documented in this file.

## [0.2.1] - 2026-12-27

### 🚀 Features

- *(scoring)* Run_scored, Percolator's I/O around caller-provided scores (#47)

### ⚙️ Miscellaneous Tasks

- Update CHANGELOG.md
- *(release)* Set version to 0.2.0

## [0.2.0] - 2026-12-25

### 🚀 Features

- *(foundation)* Scheduled sampling for inverse decoder training
- *(foundation)* Teacher-forced inverse token/sequence accuracy metrics
- *(foundation)* Mass-aware beam decoder for inverse generation
- *(foundation)* Prepare dynamic ONNX sequence and layer export
- *(foundation)* Expose symbolic cleavage output dimensions
- *(foundation)* Derive cleavage slices from runtime sequence
- *(foundation)* Derive MS2 residue slices from runtime length
- *(foundation)* Derive MS2 task expansion length dynamically
- *(foundation)* Slice relative pair features by runtime tokens
- *(foundation)* Derive residue chemistry reshape dimensions
- *(foundation)* Write instrument context vocabulary next to ONNX export
- *(f2-scorecard)* Targets subcommand dumps the cohort's observed RT/CCS/MS2 labels
- *(foundation)* Configurable pair-state widths (pair_dim, pair_ff_dim) for slim deployment students
- [**breaking**] Indicatif progress bars and Percolator-exact scoring engine (#44)

### 🐛 Bug Fixes

- *(docker)* COPY redeem-foundation-featurizer workspace member
- *(foundation)* Address inverse beam decoder review findings
- *(foundation)* Use opset13 dynamic unsqueeze inputs
- *(foundation)* Normalize dynamic MS2 shape rank
- *(foundation)* Use cleavage-length left residue slices
- *(foundation)* Source dynamic residue shape from residue ids
- *(foundation)* Slice position embeddings by runtime length
- *(foundation)* Align dynamic MS2 fragment slices
- *(foundation)* Derive attention reshape token length
- *(foundation)* Derive pair init row shape dynamically
- *(foundation)* Infer relative feature flatten length
- *(foundation)* Derive pair projection shape at runtime
- *(foundation)* Derive interaction pair bias shape dynamically
- *(foundation)* Derive interaction reshape dimensions dynamically
- *(foundation)* Derive MS2 cleavage broadcast length dynamically
- *(foundation)* Correct MS2 dynamic shape axes
- *(foundation)* Vectorize MS2 runtime batch shape
- *(foundation)* Scalarize MS2 batch shape gather index
- *(foundation)* Derive MS2 cleavage from full hidden shape
- *(foundation)* Align MS2 residue slices to runtime length
- *(foundation)* Derive MS2 head reshapes dynamically
- *(foundation)* Derive transformer attention shapes dynamically
- *(foundation)* Derive MS2 blend gate reshape dynamically
- *(foundation)* Slice position embedding by sequence axis
- *(foundation)* Slice positions with batch-safe sequence axis
- *(foundation)* Allow single-checkpoint distill post smoke
- *(foundation-onnx)* Resolve instrument_present through inference alias like native predict
- *(ci)* Gate ONNX export example on feature
- *(foundation-onnx)* Crop RT isolation bias to runtime tokens, configured pair width in fragment contracts; normalize pair widths in strict warm start; flush scorecard targets

### 💼 Other

- *(foundation-onnx)* Package_release.sh exports, gates parity/invariance, writes README and tarball
- *(foundation-onnx)* Stress parity over 160 random peptides, lengths 2-64, mixed batches
- *(foundation-onnx)* Gate package_release on 160-peptide stress parity
- Cohort comparison of foundation, students, AlphaPeptDeep and Andes predictions
- Per-family MS2 groups, extra models in comparison; ONNX op-time profiler
- *(foundation-onnx)* Int8 quantization (dynamic/static, backbone scope) with fidelity and batch-invariance check
- *(foundation)* Int8 release packaging (static QDQ, self-consistency gate), l2p<P>s distill arm, slim writer knobs
- *(foundation-onnx)* Int8 reference at own length; gate on padding sensitivity (<=2% peptides)
- *(foundation-onnx)* Keep raw-featurizer-input layers fp32 in int8 builds (1-ulp featurizer differences no longer flip int8 steps)
- *(foundation)* Address review: nonfinite gates, vocab-bounded stress ids, caller-relative paths, numeric resume, cross-fit fallback, pair-aware scorecard
- *(ms2)* Add ETD/EThcD c/z fragment channels (8-11)
- *(ms2)* Normalize c/z intensities only over modeled channels
- *(ms2)* Require prepared corpus channel count to match the model
- *(foundation)* Add `redeem properties prepare` benchmark-manifest builder
- *(manifest)* Round-trip-safe split fractions + validate written file

### 🚜 Refactor

- [**breaking**] Split workspace into reusable crates (#43)
- *(io)* [**breaking**] Drop unused PIN reader from redeem-io (#45)

### ⚡ Performance

- *(foundation)* Reuse shared post-encoder in specialist heads

### 🧪 Testing

- *(foundation)* Update exporter contracts for symbolic dimensions
- *(foundation)* Add ONNX length invariance checks
- *(foundation)* Fix dynamic fixture loading
- *(foundation-onnx)* Follow runtime-sliced relative pair constant
- *(foundation-onnx)* Cover instrument_present alias masking

### ⚙️ Miscellaneous Tasks

- Update CHANGELOG.md
- Do not auto-publish crates.io on release (git-pinned candle-onnx-export dep)
- *(foundation)* Add v0.1.3 distillation launcher and ONNX Runtime bench script
- *(foundation)* Add ONNX fixed-dimension audit
- *(foundation)* Add distillation post-processing (average, fallback, scorecard)
- Prepare all library crates and the CLI for crates.io (#46)

## [0.1.3] - 2026-12-15

### 🚀 Features

- *(cli)* Expose frozen streaming identifier
- *(foundation)* Make unified RT target objective configurable
- *(foundation)* Opt-in init seed, per-epoch checkpoints, stage gradient logging
- *(foundation)* Opt-in per-term gradient probe (term_gradient_probe_every)
- *(foundation)* Opt-in MS2 fragment tokens (specialists.ms2_fragment_tokens)
- *(foundation)* Opt-in resume_from_epoch (exact data order + LR schedule continuation; AdamW moments reset)
- *(foundation)* Opt-in CCS exposure (mobility_batch_size) and CCS length/mass prior (specialists.mobility_length_mass)
- *(foundation)* Support compact teacher distillation
- *(foundation)* Configurable specialist sizes (serde defaults = historical) + opt-in F2 scorecard warm timing
- *(foundation)* Make early stopping conservative
- *(foundation)* Add generic forward export contract
- *(foundation)* Add opt-in ONNX input graph boundary
- Export checkpoint-backed RT specialist graph
- Export second native pair interaction block
- *(foundation)* Adapt Andes peptide forms
- *(foundation)* Expose UINT32 tensor boundary
- *(featurizer)* Make candle optional; featurize_data builds plain Vecs
- *(featurizer)* Add PrecursorContext and FoundationTensorBatch::set_context
- *(foundation)* Opt-in charge_invariant_rt isolates RT from precursor context
- *(foundation)* Harden charge_invariant_rt and verify it end to end
- *(featurizer)* Exact chemistry for corpus UniMod 28/34/36/37/121/188/259/267
- *(foundation)* Opt-in per-epoch training telemetry and Trackio sync

### 🐛 Bug Fixes

- *(container)* Package supported identifier with reproducible lockfile
- *(foundation)* Reject warm starts across RT/CCS target spaces
- *(foundation)* Configure compact distillation teacher
- *(foundation)* Gate distillation terms and mask inverse distillation
- *(foundation)* Use portable Candle exporter source
- Interpolate pair interaction checkpoint namespaces
- *(foundation)* Gate parity intermediates behind onnx-export
- *(foundation)* Keep best checkpoint independent of early-stopping min_delta
- *(foundation)* Harden F2 scorecard cohort validation and teacher loading
- *(foundation-export)* Address PR #11 review (fail closed on unsupported configs, stable softplus, manifest target normalization)
- *(foundation)* Adapt batch bridge and distillation to the stack 2 APIs
- *(foundation)* Treat instrument id 0 as unknown in the Andes tensor bridge
- *(foundation)* Address CodeRabbit review on Andes batch + distillation
- Use Foundation v3 atom shape by default
- *(featurizer)* Reject out-of-range modification indices; pin v3 tryptophan graph
- *(featurizer)* Checked multiplication for declared tensor batch sizes
- *(featurizer)* Validate tensor sizes and modification sites
- *(foundation)* Let legacy checkpoints warm-start a charge_invariant_rt model
- *(cli)* Reject malformed explicit foundation training config
- *(featurizer)* Validate exact PTM placement and apply graph batches atomically
- *(telemetry)* Import Trackio inbox fragments on network filesystems
- *(telemetry)* Responsive Plotly figures sized for dashboard frames, shorter titles, line-buffered follow output
- *(foundation)* Skip TRAIN records longer than max_sequence_len in live epochs and balanced sampling

### 💼 Other

- *(foundation)* Add external measured DEV identifier benchmark
- *(foundation)* Add label-blind human reference catalog and DEV coverage audit
- *(foundation)* Diagnose independent reference catalog coverage gaps
- *(foundation)* Support three ProteomeTools synthesis worksheets
- *(foundation)* Score PT2017 source catalog on disjoint external DEV
- *(foundation)* Recover C2 catalog path within bound Singularity root
- *(foundation)* Score frozen C2 once on prospective DEV3
- *(foundation)* Preregister fixed C2 held-out TEST confirmation
- *(foundation)* Add opt-in frozen C2 inference sidecar
- *(foundation)* Recover pinned C4 ZIP with verified HTTP ranges
- *(foundation)* Add read-only F1 RT target-contract audit
- *(foundation)* Add SHA-pinned CPU Slurm launcher for F1 RT audit
- *(foundation)* Add F1 RT arm scorer on common harmonized coordinate
- *(foundation)* Add SHA-pinned CPU launcher for F1 RT arm scorer
- *(foundation)* Add F1 RT-objective A/B launcher and arm-aware auditor
- *(foundation)* F1 A/B launcher accepts F1_OUT_ROOT with free-space precheck
- *(foundation)* F1 arm scorer accepts F1_OUT_ROOT
- *(foundation)* F1 RT scorer reads frozen v0.52 checkpoints opt-in by metadata version
- *(foundation)* F1 arm scorer launcher selects pinned binary by name
- *(foundation)* F1-F MS2 error-shape analysis on 62823987 matched cohort
- *(foundation)* F2-A fixed source-stratified scorecard (select/score) and summary
- *(foundation)* F2-A scorecard CPU launcher
- *(foundation)* F2-A launcher on standard partition, 12 h limit
- *(foundation)* F2-B seed-replicate launcher for the 62709585 recipe
- *(foundation)* F2-B step-1 CPU scoring of seed replicates on fixed F2-A cohort
- *(foundation)* F2-B scoring labels ep6/ep8/ep10
- *(foundation)* F2-B step-1 rules 2-5 evaluator
- *(foundation)* F2-C 4-phase per-term gradient probe launcher
- *(foundation)* F2-C per-term gradient summary
- *(foundation)* F2-D scorecard TRAIN partition via F2_PARTITION=train
- *(foundation)* F2-D TRAIN-sample fit-vs-generalize scoring launcher
- *(foundation)* F2-D seen-record rebuild (checked against training_exposure) in launcher
- *(foundation)* F2-D preregistered rule evaluator
- *(foundation)* F2-D evaluator uses max(MDE, 2 x record CI half-width) as written in the rule
- *(foundation)* F2-E training-budget launcher (F2E_EPOCHS, default 30)
- *(foundation)* F2-E scoring launchers (val ep10/20/30, TRAIN ep30) and seen v2
- *(foundation)* F2-E preregistered budget-rule evaluator
- *(foundation)* F2-F arms in the budget launcher (F2F_MS2_TOKENS, F2F_ARM_TAG, F2F_EXPECTED_COMMIT)
- *(foundation)* F2F_EXPERIMENT run-root option (default F2-E folder)
- *(foundation)* F2-F scoring launchers (env-driven checkpoints) and rule evaluator
- *(foundation)* F2-F scorers take F2F_BIN (token-head-aware scorer) and an optional F2-E control checkpoint
- *(foundation)* Re-root F2 launchers to /nfs/research/juan/singj (project moved out of DIA/) and add opt-in F2F_RESUME_RUN/F2F_RESUME_EPOCH
- *(foundation)* F2-F Val scorer reads later epochs from a resume folder (F2F_LATE_RUN0/1/2)
- *(foundation)* F2-G numpy safetensors checkpoint averaging (uniform f32 mean) with self-test
- *(foundation)* F2-G averaging accepts a single checkpoint (round-trip check)
- *(foundation)* F2-G averaging score job and preregistered evaluator
- *(foundation)* Opt-in F2H_RT_OBJECTIVE=Harmonized in the F2 launcher (default render unchanged)
- *(foundation)* F2-H scorers (optional F2F_SCORE_EXPERIMENT, rtharm arm) and preregistered evaluator
- *(foundation)* F2-I MS2 fragment-ladder coverage audit (read-only, TRAIN)
- *(foundation)* Opt-in F2I_MOBILITY_BATCH and F2I_CCS_LENGTH_MASS in the F2 launcher (default render unchanged)
- *(foundation)* F2-I scorers accept redeem_f2i_ccs_ms2_20261113 and arm ccsx; optional F2F_CONTROL_LABEL (default unchanged)
- *(foundation)* F2-I preregistered evaluator (CCS primary, RT/MS2 guard, TRAIN CCS length-bias mechanism)
- *(foundation)* F2-I arm tag ccslm (C2 length/mass prior only) in launcher and scorers
- *(foundation)* F2-I evaluator takes optional F2I_ARM (ccsx default, ccslm for the C2-only arm)
- *(foundation)* Remove legacy predictor path
- Describe v3 pair encoder graph slice
- Stabilize checkpoint tensor table export
- Emit executable joint export heads
- Add explicit model export hook
- Add atom input export hook
- Export atom input gemm slice
- Export atom mask application
- Export native graph message slice
- Match graph degree clamp semantics
- Export graph-to-residue pooling slice
- Export residue embeddings to ONNX
- Correct task token ONNX graph
- Export native pair initialization slice
- Fix pair relative projection export
- Validate pair interaction export graph
- Export final output normalization slice
- Reject incomplete foundation forward composition
- Lower specialist transformer feed-forward slice
- Lower native mobility self-attention block
- Report foundation composition blocker precisely
- Add model-owned ONNX export boundary
- Compose task and residue pair input
- Compose pair interaction chain
- Compose foundation post-encoder graph
- Compose foundation RT specialist graph
- Compose native CCS specialist graph
- Wire native MS2 context transformers
- Lower native MS2 fragment blocks
- Report unsupported enabled MS2 variants
- Add exact MS2 residual blend
- Expose native encoder export boundary
- Expose encoder model boundary
- Document encoder export hook blocker
- Add model-owned encoder export hook
- Strengthen encoder export boundary blocker
- Validate encoder checkpoint namespaces
- Mask padded atoms in chemistry export
- Derive specialist contexts from public inputs
- Align contextual MS2 task dimensions
- Keep task tokens active in export masks
- Emit checkpoint-backed forward ONNX graph
- Finish RT CCS MS2 ONNX parity
- Make parity fixtures explicit
- Reuse cached teacher labels; cap training threads
- Add --size medium
- Opt-in task_weights [rt, ccs, ms2] in FoundationDistillConfig
- Add Foundation v3 tensor layout contract
- Address CodeRabbit review on PR #22
- Drop accidentally committed __pycache__
- Document empty-bucket renormalisation and MS2/CCS overlap
- Address review (raw spectra eligible, sampler before outputs, finite share sum)
- Plan epochs on live TRAIN size; recompute mobility consensus metadata after filtering
- Record_embeddings/instrument_embedding_tables API and foundation_embed probe example
- Spread instrument-swap records across dataset families
- Instrument ontology (PSI-MS) and per-raw-file acquisition metadata survey
- Awk tuple counting in column order, uniform-SDRF conflict override, TOF beam CID
- Consistent derived tuple layout, fragment rows, generic series terms, more filename tokens, Thermo CID
- Export training-context sidecar (run/source/accession/label keys) and instrument-context vocabulary
- Original-accession wins for reanalysed raw files; Orbitrap-only CID labels are HCD; source overrides
- Merge reanalysed raw files by evidence strength; filename overrides copied project instruments; activation-aware hybrid analyzer
- Structured acquisition context (factorized instrument-context embedding, corpus sidecar lookup, hierarchical context dropout, inference aliases, ONNX fold)
- Apply acquisition context after benchmark validation so manifests and corpus fingerprints stay source-native
- CodeRabbit fixes (energy units and CV annotations, FAIMS evidence, safe gzip|awk with status checks, .d name hints, (energy,unit) consensus, accession-qualified keys for reused raw names, source name alias, evidence-free source rows audit-only, hybrid MS2 analyzer variants)
- CodeRabbit fixes (property-stage instrument dropout, coarser-parent validation, TSV quoting, UTF-8 safe accession, accession-qualified run keys, required/atomic factor folding, explicit-id inference alias, folded embedding tables, factor-compatible warm start, sidecar in embed probe)
- F2_CONTEXT_ABLATION (full,no_nce,series,vendor,unknown) to score what callers may not know
- Hybrid analyzer suffix only from SDRF evidence; unitless HCD energies are NCE only on Thermo Orbitrap/Astral; protocol model refines a same-series filename hint
- Blind-context generalization (NCE dropout, blind peptide+charge views, dataset holdout, blind validation metrics + Trackio blind/*)
- Opt-in spread_validation_metrics (per-epoch metrics over the whole Validation partition, not its first sources)
- Acquisition-invariant CCS (MS2-key attention mask + NCE/instrument-free RT/CCS specialist context), CCS relative-error/bias/by-charge validation metrics, scorecard summary with CCS relative error
- Import embedding probe analyzer (as used for f3a_ep9 report)
- Blind mode, PRIDE accession column, exact context ids, cohort-bounded swaps for structured checkpoints
- Embedding report with UMAP, blind context, held-out vs seen dataset clustering; Trackio uploader
- Probe guard, pandas 3 string arrays, tribrid/ion-trap classes
- Keep suptitle clear of panel titles
- Bound t-SNE/UMAP/kNN neighbourhoods by cohort size, tolerate empty swap and all-unknown cohorts; uploader matches only analyzer PNG kinds (CodeRabbit)
- Bound probe PCA/kNN by smallest training fold, drop classes under 5 records, exclude self by identity in kNN, never pair a record with itself in the reference, clear stale label assets (CodeRabbit)
- Uniform weight averaging of checkpoints from one run
- Per instrument class (--by-instrument) and held-out vs seen split (--holdout)
- Optional CCS floor for per-epoch validation metrics (validation_metric_min_ccs_records)
- CCS label agreement between CCS sources on shared identities

### 🚜 Refactor

- *(foundation)* Quarantine historical checkpoint implementations
- *(foundation)* Port verified streaming identifier to develop
- Move Foundation featurizer to top-level redeem-foundation-featurizer crate

### 📚 Documentation

- *(foundation)* Init_seed seeds the CUDA RNG for all later device draws
- *(foundation)* Model card for the current best unified checkpoint (rtharm, F2-H)
- *(foundation)* Clarify legacy predictor compatibility

### 🎨 Styling

- *(foundation)* Format export manifest
- *(foundation)* Format ONNX export hooks

### 🧪 Testing

- *(foundation)* Preserve CCS target-space contract in production runtime
- *(foundation)* Pin full-model-block requirement for rt_objective override
- *(foundation)* Cover inverse distillation gating, frozen teacher, and compatible warm start
- *(foundation)* Cover forward teacher distillation gating and frozen teacher
- *(foundation)* Prove greedy prefix decoding matches teacher forcing
- *(foundation)* Measure compact v3 encoder candidate
- Dry-count compact foundation v4
- Update foundation exporter error assertions
- Assert exact MS2 export graph
- *(foundation)* Align exporter graph contracts
- *(foundation)* Lock specialist context contracts
- Define Foundation v3 parity fixtures
- *(featurizer)* Emit and pin golden v3 tensors for fixture cases
- *(featurizer)* Commit golden v3 tensors (force-added past *.tsv ignore)
- *(featurizer)* Keep fixture context consistent with training semantics
- *(foundation)* Emit candle expected RT/CCS/MS2 for fixture cases and verify ONNX parity
- *(foundation)* Assert record/collator path equals predict_tensor_batch; derive fixture context via set_context
- *(featurizer)* Pin byte-level legacy tensor digest for slim and properties featurizers

### ⚙️ Miscellaneous Tasks

- Update CHANGELOG.md
- Pin Python 3.12 in the Rust build job (PyO3 0.22 rejects the runner's Python 3.14)
- *(foundation)* Keep PR library-only and update PyO3
- Record redeem-foundation-featurizer in Cargo.lock
- Bump all redeem crates to 0.1.3

## [foundation-v0770-production-freeze] - 2026-10-06

### 🚀 Features

- Add missing Cargo.lock and redeem-openms-ffi to Dockerfile
- Update CLI argument handling to use PathBuf for model_path, inference_data, and output_file
- Enhance pretrained model handling in CLI and update documentation

### 🐛 Bug Fixes

- Remove Cargo.lock copy from Dockerfile
- Improve alignment stress test
- RL

### 💼 Other

- Changes
- Corpus
- Checkpointing
- Dataset stuff
- Msp spec lib reader
- Notebook
- Nb
- Notebook

### ⚙️ Miscellaneous Tasks

- Update CHANGELOG.md
- Clean up compilation warnings (unused imports, mut, dead code assignments)
- Install rustfmt in nightly toolchain for xgboost build script
- Ensure xgboost deps dir exists in rust workflow
- Use system libxgboost for xgboost builds

## [0.1.2] - 2026-05-06

### 🚀 Features

- Enhance fine-tuning functionality with optional validation data and early stopping
- Update tqdm dependency and enhance progress bar implementation with dynamic description updates
- Update project metadata in Cargo.toml, add LICENSE file, and include pretrained models
- Add GitHub Actions workflow for publishing crates to crates.io
- Add initial implementation of redeem-openms-ffi with Cargo.toml and README.md
- Add package-prebuilt.sh script for building and bundling redeem-openms-ffi
- Update Cargo.toml and README.md to include redeem-openms-ffi crate
- Add GitHub Actions workflow for releasing OpenMS FFI
- Enhance FFI tests by adding model extraction and validation functions
- Update build profile for redeem-openms-ffi and adjust packaging script
- Update FFI build process to use custom profile for improved packaging
- Add optional legacy model support and update dependencies in Cargo.toml
- Update README.md to clarify OpenMS integration scope and feature set
- Add fine-tuning support for RT, CCS, and MS2 models with new configuration struct
- Bump version to 0.1.2 for multiple packages in the project
- Update fine-tuning fixture generation in tests with structured data

### 🐛 Bug Fixes

- Update include path in Cargo.toml to specify modification.tsv file
- Update README.md for dependency specifications and asset directory structure
- Update crate status and installation instructions in README.md
- Update crate status for redeem-cli and redeem-openms-ffi in README.md

### ⚙️ Miscellaneous Tasks

- Update CHANGELOG.md

## [0.1.1] - 2026-03-16

### 🚀 Features

- Add version detection for redeem_properties package
- Refactor tests to use locate_pretrained_model for model paths
- Implement configured pretrained-models directory resolution

### 💼 Other

- Add support for x86_64-unknown-linux-musl target in release workflow

### 🚜 Refactor

- Update pretrained model directory handling for cross-platform compatibility

### ⚙️ Miscellaneous Tasks

- Enhance CHANGELOG update process with branch detection and push handling
- Update CHANGELOG.md

## [0.1.0] - 2026-02-22

### 🚀 Features

- Make function to download pretrained models public and update function name
- Refactor bidirectional LSTM implementation for improved performance with batch sizing and readability
- Fix CUDA error in LSTM weights by temporarily using CPU device for forward pass
- Add examples for loading and fine-tuning alphapeptdeep models
- Add GBDT Classifier to Redeem project
- Add pi0 estimation to P-P plot in redeem-classifiers crate
- Update ReDeeM README with usage instructions and note about crates availability
- Update plot functions in redeem-classifiers crate
- Add x-axis title to score histogram plot in redeem-classifiers crate
- Update pi0 estimation in P-P plot for redeem-classifiers crate
- Add DataTables and FileSaver.js for interactivity and downloading in report module
- Update DataTables and FileSaver.js dependencies for interactivity and downloading in report module
- Add JavaScript for tabs in report module
- Add box plot function to redeem-classifiers crate
- Update plot_score_histogram function in redeem-classifiers crate
- Add legend orientation to scatter plot in redeem-classifiers crate
- Improve table container
- Add colResize feature to DataTables in report module
- Update DataTables colResize CSS link in report module
- Add web_gl_mode for large data in scatter plot
- Update legend orientation in scatter plot to vertical
- Generate random plot IDs for each plot in the report
- Add installation instructions for XGBoost library in README.md
- Fix typo in log message for Input26aaModPositionalEncoding::forward method
- Add new modules for training and loading data in redeem-cli
- Add Dockerfile for CUDA-based application containerization
- Add inference functionality to redeem-cli
- Implement custom error handling for TDC calculations
- Add error handling for Experiment initialization and validation
- Add redeem-properties-py PyO3 bindings package
- Add from_pretrained constructor to RTModel, CCSModel, MS2Model
- Accept modified peptides directly in predict; auto-parse mods
- Return fragment annotations alongside MS2 intensities in predict
- Annotate CCS predict output with charge state per peptide
- Add predict_df methods returning pandas/polars DataFrames
- Add pretrained feature for redeem-properties integration
- Add dynamic layer construction for DecoderLinear from VarMap
- Infer hyperparameters dynamically for CCS and RT models' decoders
- Add hyperparameter inference for CNN-Transformer models
- Update model constructors to accept optional constants path
- Make constants_path optional in CCSModel and MS2Model constructors
- Add functions to locate and validate pretrained models in Python
- Add optional output denormalization for model predictions
- Add CCSCNN model prediction example with detailed output
- Enhance model name mapping in from_str for pretrained models
- Add model architecture retrieval and detailed summaries for CCS, MS2, and RT models
- Add parameter count and summary methods for RT, CCS, and MS2 models
- Add multiplier and exclude_zeros parameters to MS2Model predictions
- Add PropertyPrediction class for unified peptide property predictions
- Add rustyms dependency and mz_utils module to enhance functionality
- Add m/z computation functions and enhance MS2Model and PropertyPrediction for m/z annotation
- Add unified prediction functionality with PropertyPrediction for combined RT, CCS, and MS2 outputs
- Enhance CCS and MS2 models with input expansion and ion mobility annotation
- Enhance MS2Model with precursor m/z annotation and update Rust model wrappers
- Add comprehensive tests for RT, CCS, and MS2 models with DataFrame support and annotations
- Implement utility functions for computing precursor and product m/z values from ProForma notation
- Update Python wheel and source distribution workflows to include pretrained features
- Add Sphinx documentation structure with Makefile, requirements, and initial content
- Add custom CSS and logo for Sphinx documentation theme
- Add new logo images for dark theme in documentation
- Add README.md for Sphinx documentation setup and usage instructions
- Add GitHub Actions workflow for building and uploading Sphinx documentation
- Add Read the Docs configuration for building documentation
- Implement Array2 and Array1 structures with associated methods for matrix and vector operations
- Enhance SVM example to accept CSV path and column count from CLI arguments
- Add reporting functionality to SVM and XGBoost examples, including score distribution plots
- Add preprocessing utilities and integrate scaling and normalization options in SemiSupervisedLearner
- Update dependencies and improve prediction output formatting in examples and models
- Add report-builder dependency and re-export Report and ReportSection
- Add pretrained model support and enhance CLI options for inference
- Implement Percolator .pin TSV reader and related utilities
- Add scoring functionality for Percolator .pin files with semi-supervised classifier
- Introduce RankGrouping for enhanced rank inference and deduplication in scoring
- Add feature_weights method to ClassifierModel and implement in SVMClassifier for linear feature importances
- Add HTML report generation for scoring results with histograms
- Add support for SVM and XGBoost models in CLI with report generation toggle
- Add warmup_fraction parameter for learning rate scheduling in training functions
- Update logo images
- Implement pretrained model loading and caching functionality
- Enhance PyPI publishing workflow with environment and permissions
- Add BSD 3-Clause License file
- Update pyproject.toml with additional metadata and classifiers
- Update version to 0.1.0 in pyproject.toml
- Add workflow to generate changelog and release notes
- Add README.md for redeem-properties library with installation and usage instructions
- Add README.md for redeem-classifiers library with detailed features, installation instructions, and usage examples
- Add GitHub Actions workflow for releasing CLI binaries
- Add comprehensive tests for redeem_properties functionality
- Add Docker publish workflow and update Dockerfile for multi-stage build
- Update CLI to allow optional config paths and print templates when not provided
- Add download_pretrained_models function and update tests for its existence

### 🐛 Bug Fixes

- Remove linux specific and unused imports for bilstm
- Fix loss computation for rt cnn lstm model during fine tuning.
- Correct loss computation for rt cnn lstm model during fine tuning
- Put bert weights on CPU since layerNorm is not implemented for CUDA
- Squeeze instrument indices tensor
- Remove instrument_indice squeezing
- Modication name and indice retrieval
- Correct display formatting for ExperimentError single class message
- Ensure version is correctly specified in pyproject.toml
- Downgrade ndarray version to 0.15 to match numpy's dependency
- Rename redeem_properties_py function to _lib for consistency
- Update model and constants paths to use pretrained models directory
- Update CCS and MS2 prediction parameters for consistency and clarity
- Update light theme logo path in Sphinx configuration
- Correct light-svm dependency version in Cargo.toml and add clarification comment
- Update prediction conversion to f64 in GBDT example and enhance SVM scorer error handling
- Correct URL formatting for pretrained models
- Correct path formatting for pretrained models and add unit test for model download
- Update error handling for model type parsing in handle_classifiers function
- Update plotly usage for histogram layout and improve label handling in scoring functions
- Update tqdm dependency to version 0.8.0
- Update logo image sources for light and dark color schemes in README
- Update workflow to trigger on both master and develop branches
- Update Python installation instructions and import paths in README
- Remove optional embedding of pretrained model files from Cargo.toml
- Update tqdm dependency to use specific git branch
- Add error module and handle Experiment creation errors
- Remove ndarray dependency from Cargo.toml
- Update pretrained model string matching for consistency
- Update pretrained model resolution to use architecture method
- Update Read the Docs configuration for Python and Maturin installation
- Update Rust version to 1.86 in Read the Docs configuration
- Update Rust version to 1.91 in Read the Docs configuration
- Update Read the Docs configuration to omit pretrained feature during build
- Update TODO list to save target normalization min/max values in safetensor
- Clean up .gitignore by removing unnecessary comments and ensuring proper formatting
- Update README to correct terminology from "rescoring" to "scoring" for classifiers
- Update README links to point to correct README files for each crate
- Update Dockerfile to copy Cargo.lock for dependency management
- Correct project name format in pyproject.toml

### 💼 Other

- Fine tuning of rt cnn-lstm model and add tqdm logging
- Progress logger to dynamically update desc
- Cargo to use feature branch of tqdm for dynamic desc update
- Peptide data structure to hold peptide information and optional peptide property  outputs
- Data handling module
- PeptideData structure to models and add fine-tuning method for CCS
- MS2 fragment intensities to PeptideData structure and add fine-tuning for MS2 bert model
- Method to download pretrained models
- Method `get_modification_string` to retrieve modifications from modification tsv
- Update num_batches for progress logger
- TODOs
- Todos
- AtomicF64 import
- Update dependencies
- Trace messages during SVM fitting
- Readme
- Method to load tensors from pytorch pth files or safetensor files
- MesaTeE GBDT classifier to SemiSupervisedLearner
- Examples
- Scatter plot
- Data table in report
- Plot auto sizing based on window
- Properties cargo dependencies for candle
- TransformerEncoder and SeqTransformer block
- Encoder26aaModChargeCnnTransformerAttnSum implementation
- Readme
- RT Norm struct to set type of normalization
- Modification.tsv asset
- Bilstm forward with state
- Type annotation for bilstm
- Update Python bindings installation to remove unnecessary features flag
- Remove unnecessary features flag from wheel build command
- Update reqwest dependency to disable default features and enable rustls-tls
- Update macOS target versions to use 'macos-latest'

### 🚜 Refactor

- Update device handling in bilstm.rs and building_blocks.rs
- Update device handling in bilstm.rs and building_blocks.rs
- Update fine-tuning method to include batch size parameter, refactor rt model fine tuning with batch sizing
- Update fine-tuning method to include batch size parameter and improve ccs model fine-tuning with batch sizing
- Update fine-tuning method to include batch size parameter and improve ms2 model fine-tuning with batch sizing
- Move get_asciii_indices to featuize
- Remove unused import in bilstm.rs file
- Update featurize.rs to remove unused import and align with recent changes
- Refactor PredictionResult and PredictionValue types
- Add ion mobility to CCS conversion
- Fine-tuning log message
- Update fine-tuning log message for model training
- Update ModelParams and ModelType
- Add SVM classifier to redeem-classifiers crate
- Remove rayon parallel processing for fine-tuning
- Update forward pass in MS2BertModel
- Update LSTM forward pass in Encoder26aaModCnnLstmAttnSum and Encoder26aaModChargeCnnLstmAttnSum
- Add CUDA support for candle-nn and candle-transformers crates
- Update ModelParams and ModelType
- Remove commented out code in ModelType enum
- Update feature scores log message in log_input_data_summary
- Remove unused code and update cross-validation log messages
- Add SVM and XGBoost semi-supervised learning examples
- Add class percentage balance options for training in SemiSupervisedLearner
- Add log message for training data selection in SemiSupervisedLearner
- Update log message for training data selection in SemiSupervisedLearner
- Comment out remove unlabelled psms
- Update loss type handling in GBDTClassifier
- Update loss type handling in GBDTClassifier
- Comment out unused code in psm_scorer.rs
- Update log message for training data selection in SemiSupervisedLearner
- Remove redundant sentence in redeem-properties crate's README.md
- Update model structs to use 'static lifetime for VarBuilder
- Update model structs to use 'static lifetime for VarBuilder
- Update ModelClone trait to include Send and Sync bounds
- Update DLModels struct to remove unnecessary Arc and Mutex wrappers for model fields
- Update peptide modification handling to support mass shifts and UniMod annotations
- Peptide encoding
- Bilstm
- Optimize peptide sequence featurization and one-hot encoding
- Update RTCNNLSTMModel forward method to improve performance and readability
- Update redeem-properties crate models to remove unused imports and improve code organization
- Update RTCNNLSTMModel forward method to improve performance and readability
- Add RT-CNN Transformer model and update redeem-properties crate models
- Add early stopping to property training
- Remove unnecessary cargo update command in Dockerfile
- Update dependencies and descriptions in Cargo.toml files
- Update redeem-properties crate models and add new modules for training and loading data in redeem-cli
- Add new modules for training and loading data in redeem-cli
- Update Dockerfile to optimize build process and clean up artifacts
- Add CCSCNNTFModel implementation
- Update RTCNNTFModel implementation and remove unused code
- Improve regex pattern for extracting modification indices in peptdeep_utils.rs
- Update redeem-properties crate models for CCS prediction
- Add new fields to load_peptide_data function in redeem-cli
- Add stats module to redeem-properties crate, and add lr scheduler
- Add precursor mass field to PeptideData struct in redeem-properties crate
- Add plot_training_metric function to redeem-cli crate
- Update early stopping logic in ModelInterface implementation
- Update plot_losses function in redeem-cli crate
- Update config loading logic in redeem-cli crate
- Update RT-CNN-LSTM and RT-CNN-Transformer models in redeem-properties crate
- Update hidden_dim and decoder size in CCSCNNTFModel
- Clean up trace comments
- Update peptide data loading logic in redeem-cli crate
- Update PeptideData struct to use u8 for string fields
- Update mod_to_feature loading to use Arc for key in RTCNNTFModel and CCSCNNTFModel
- Improve error handling in redeem-cli crate
- Optimize contiguous operations in building_blocks.rs
- Update rank feature based on new classifier scores
- Update examples in classifiers crate
- Update rank feature and log rank changes in Experiment class
- Set log level to debug in main function
- Update loading of modifications to use byte slice instead of file path
- Update data handling to use TargetNormalization instead of RTNormalization
- Add once_cell dependency for redeem-properties crate
- Update normalization field in Redeem CLI properties
- Update loading of modifications to use byte slice instead of file path
- Update training configuration in redeem-properties crate
- Update AAEmbedding constructor signature to accept VarBuilder instead of Device
- Update semi-supervised learning to return updated  ranks along with predictions
- Update Redeem CLI to use RTCNNTFModel for inference
- Update data handling to extract "rank" feature column as 1D array of `u32`s
- Improve bidirectional LSTM input handling for contiguous tensors
- Improve bidirectional LSTM input handling for contiguous tensors
- Improve initialization of hidden states in BidirectionalLSTM
- Improve bidirectional LSTM forward and backward processing
- Clone contiguous tensor in BidirectionalLSTM for improved handling
- Improve logging in BidirectionalLSTM backward processing
- Update Dockerfile to separate build and runtime stages, improve CUDA handling
- Use pretrained module registry for from_pretrained constructors
- Enhance documentation for locate_pretrained function to clarify model path resolution
- Replace ModelParams with ModelConfig across classifiers and update related implementations
- Replace SemiSupervisedModel with ClassifierModel trait and update related implementations
- Remove unused utils module from model implementations
- Clean up imports and enhance SemiSupervisedLearner with max_iterations parameter
- Enhance SVM and XGBoost classifiers with improved parameter handling and logging for fallback scores
- Reorganize module imports for clarity and consistency across building_blocks, lib, models, and utils
- Improve code readability and structure in BidirectionalLSTM implementation
- Simplify DecoderLinear and DecoderMLP implementations with improved error handling and logging
- Remove unused projection weight field from Encoder26aaModCnnTransformerAttnSum and Encoder26aaModChargeCnnTransformerAttnSum
- Improve code organization and readability in featurize.rs with consistent formatting and sequential accumulation
- Clean up imports and improve formatting in nn.rs for better readability
- Adjust training mode default to false in RTCNNLSTMModel and update dropout application in CCSCNNLSTMModel
- Add TargetNormalization and train_var_prefixes parameters to training and fine-tuning methods in CCS, MS2, and RT model wrappers
- Enhance CCSCNNTFModel and RTCNNTFModel with flexible decoder head selection and improved constructor methods
- Simplify CNN output handling in Encoder26aaModCnnTransformerAttnSum and Encoder26aaModChargeCnnTransformerAttnSum by removing unnecessary pre-projection copy
- Clean up RTCNNTFModel constructor by removing unnecessary comments and improving clarity in varmap handling
- Clean up whitespace and improve formatting in TargetNormalization and PeptideData structures
- Reorganize imports and clean up whitespace in logging module
- Reorganize imports and improve formatting in peptdeep_utils.rs
- Enhance TrainingStepMetrics by adding MAE, RMSE, and R² calculations and updating metric summaries
- Reorganize imports and improve formatting in utils.rs
- Consolidate import statements and improve formatting in alphapeptdeep examples
- Improve encoder variable scoping and set training mode in CCSCNNTFModel
- Reorganize imports and improve logging format in main.rs
- Add candle-nn dependency to Cargo.toml
- Improve formatting and organization of code in util.rs
- Simplify header index lookup and improve normalization logic in load_peptide_data
- Clean up imports and enhance PropertyTrainConfig with additional normalization and head type fields
- Reorder module declarations and improve sample_indices function documentation
- Enhance write_peptide_data function to include original targets and improve header handling
- Reorder imports in xgboost.rs for improved organization
- Improve MS2 target tensor construction with enhanced error handling and logging
- Update prediction and target extraction to use flatten_all for improved tensor handling
- Update pretrained models URL and paths for new pretrained models added
- Move individual crates out of crate folder into main root project
- Remove test_basic.py as part of codebase cleanup
- Reorganize CI workflow for Rust and Python tests

### 📚 Documentation

- Update title in index.md for clarity and consistency
- Add README with examples for redeem-classifiers usage
- Enhance module documentation across the crate with detailed descriptions
- Update README.md to enhance project description and usage examples
- Add closing code block for Unified prediction section in README
- Update README to emphasize CLI is still under development
- Update examples to include necessary imports and correct assertions
- Add badges for Rust, PyPI, and documentation in README
- Update getting started guide to clarify pretrained model downloads

### 🧪 Testing

- Ensure pretrained models are downloaded before tests that require them
- Ensure pretrained models are loaded before running tests
- Import necessary modules for testing SemiSupervisedLearner
- Set up virtual environment for Python dependencies and tests

### ⚙️ Miscellaneous Tasks

- Update dependencies and add new crates
- Add report module and plots module to redeem-classifiers crate
- Update env_logger dependency to version 0.8.4
- Update xgboost dependency to use custom repository and branch
- Update XGBoost and Linfa dependencies for SVM classifier support as optional features
- Update xgboost dependency to use custom repository and branch that is more up-to-date
- Update model type handling for XGBoost and SVM classifiers for optional feature dependency
- Update xgboost dependency to use custom repository and branch for more up-to-date version
- Update Xxgboost test
- Remove ndarray_stats
- Change rust-xgboost path back to git url
- Add trace logs for one hot encoded data and input tensor devices
- Refactor one_hot method for improved readability and error handling
- Update instrument_indices logging to use f64 type
- Update instrument_indices logging to use f32 type
- Improve logging and device handling in MetaEmbedding::forward method
- Update logging for charges and nces in MetaEmbedding::forward method
- Add debugging trace logs for debugging shape/device issues
- Update charge variable type to integer in peptdeep_utils.rs
- Update AAEmbedding with trace logs
- Update in MS2BertModel::forward method
- Add trace logs for debugging shape/device issues in AAEmbedding and Input26aaModPositionalEncoding
- Add trace logs for encoding peptide sequence and tensor shape in ModelInterface::encode_peptide method
- Refactor get_aa_indices to filter out invalid amino acid characters
- Update gbdt dependency to use custom branch for decision function support
- Update GBDTClassifier to use decision_function for predictions
- Update logging level for invalid amino acid characters in get_aa_indices method
- Update XGBoost parameters for semi-supervised learning
- Update XGBoostClassifier evaluation matrix label to "eval"
- Update XGBoost parameters for semi-supervised learning example
- Update XGBoostClassifier to use auc for eval early stopping
- Add Clone trait implementation for ModelInterface
- Update dependencies in redeem-properties crate
- Comment out debug print statements in Encoder26aaModCnnLstmAttnSum
- Add concurrency settings to GitHub Actions workflows for docs and Rust
- Update Docker publish workflow to trigger on release events only

### ◀️ Revert

- Apply_bidirectional_layber and forward_wtih_state in bilstm to earlier version before refatoring

## [0.1.0-alpha] - 2025-02-06

### 🐛 Bug Fixes

- Forgotten commits, and getting ms2 prediction model forward method to work
- Process intensity predictions to output
- Use var_store ref in ccs encoder
- Make aa_size from constant yaml optional
- Ccs decoder dimensions
- Some bugs with xgboost and change some parameters for objective method
- Add log dependency to cargo

### 💼 Other

- Initial commit of refactoring and abstraction from sage impl
- README
- Cargo toml
- Fine tuning method
- Bulding blocks for ms2 bert model
- Peptdeep ccs prediction model
- Test for loading from pytorch pth model
- README
- Peptide encoding to CCS model
- Prediction method, and fix bugs in SeqAttn
- Main ccs model interface
- Ms2 model interface
- Todo
- Todo
- Todo
- Print statements
- Readme
- Get device from string
- Print statements
- Model_interface
- DLModel structure to hold rt, im and ms2 models
- Ccs to mobility util:
- SelectKBest univariate feature selection with F-score regression
- TODO
- Experiment struct for holding PSM score data for semi-supervised learning
- Xgboost classfiier model
- Target-decoy comp qval estimation
- Semi-supervised learner and xgboost model
- Lib parts
- TODO
- Readme
- Minor
- Minor
- Logo
- Readme
- Param struct to DLModels to so set instrument and nce values
- Nce to f32
- Rust version to stable rust release on compute canada
- Model params struct to control model param flexibility
- Serialize/deserialize ModelParams
- Serde improt and depend
- Clone to ModelParams
- Cargo to huggingface candle and add cuda feature
- Device type retrieval
- Cargo add cuda as a feature to avoid failure on machines without GPU
- Add tqdm logging interface
- Tqdm and rayon to dependency
- Sysinfo for getting resident set size

### 🚜 Refactor

- Move property prediction into a separate crate
- Add properties prediction create and add more modules to building block
- Peptdeep RT model

### ⚙️ Miscellaneous Tasks

- Cleanup pept deep utils

<!-- generated by git-cliff -->
