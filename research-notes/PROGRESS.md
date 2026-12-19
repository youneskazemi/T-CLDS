# Thesis research progress

This is the running record of thesis milestones, inspected evidence, decisions, and open questions. Keep dated entries append-only so they can later support the thesis defense narrative. Separate verified observations from interpretations and proposed work.

## Current project

- **Working title:** Temporal Contrastive Learning Dual-Stage Graph for Social Recommendation (T-CLDS).
- **Research direction:** temporal extension of the original CLDS social recommender.
- **Methodology:** being designed separately; current code work is source and dataset inspection.

## Progress log

### 2026-12-17 — Original CLDS source and data inspection

**Scope and method**

- Inspected the original repository `mgf9505/CLDS-master`, checked out at commit `5dd936e16450e7513f109d0826d13b2e46714ce9` under `CLDS-original/`.
- Read source, README, and shipped data formats. Used read-only binary inspection on Ciao's MATLAB file to identify its matrix name, dimensions, and sample values.
- No model training was run. No source or dataset files were edited.

**Verified observations**

- CLDS reads pre-split train/test files and trust links. The loader's user-item records have only user and item identifiers; the code does not perform chronological splitting.
- Raw Ciao includes `rating_with_timestamp.mat`, containing a MATLAB `rating` matrix sized 284,086 × 6. The sixth column has epoch-like sample values, but the repository does not provide the column schema, so its timestamp semantics and units remain unverified from repository evidence alone. The CLDS loader ignores this raw file.
- Raw LastFM listening records contain user, artist, and listening weight, without interaction times. LastFM tag-assignment timestamps are present, but are not listening-interaction timestamps and are not consumed by CLDS.
- The current model constructs static SciPy adjacency matrices, converts them to sparse PyTorch tensors, and stores no trainable edge values. The code propagates embeddings through these fixed matrices.
- The higher-order interaction matrix is formed from user-user and item-item co-occurrence products, then cached as `.npz`; LastFM cache files are included in the repository. Ciao and Douban caches are not present in the checkout.
- CLDS's `computer(epoch)` has a first stage for epochs below 2000 and a later contrastive stage for epochs at or above 2000, inside one training loop and using the same optimizer wrapper.
- A potential implementation bottleneck is dense interaction-matrix materialization in social similarity construction, followed by a scan across items for each trust edge. Ciao's dimensions make this especially costly.
- A normalization detail to investigate: higher-order `norm2_adj` uses the first-order degree matrix on its left multiplication and the higher-order degree matrix on its right.

**Source evidence**

- Data loading and fixed split consumption: `CLDS-original/dataloader.py:158-190`.
- Interaction matrix construction: `CLDS-original/dataloader.py:179-185`.
- Interaction and higher-order adjacency construction, normalization and cache: `CLDS-original/dataloader.py:269-329`.
- Social similarity and graph construction: `CLDS-original/dataloader.py:371-440`.
- Contrastive graph construction/propagation and epoch branch: `CLDS-original/model.py:113-227`.
- BPR, regularization, attribute and contrastive BCE losses: `CLDS-original/model.py:242-277`; optimizer/backpropagation: `CLDS-original/utils.py:12-34`.
- Single training loop and evaluation schedule: `CLDS-original/main.py:38-68`.
- LastFM raw data schema: `CLDS-original/data/raw/lastfm/readme.txt:60-70, 94-107`.

**Interpretation for the defense narrative (not yet a proposed method)**

- The baseline's training graph is static and its processed inputs discard event order. This establishes a concrete temporal-information gap between raw Ciao data and the current CLDS pipeline; it does not yet establish that raw Ciao timestamps are suitable or correctly mapped for the proposed experiments.
- Any temporal extension that learns edge weights will need to keep edge values and any weight-dependent normalization inside the differentiable computation path. The current cached SciPy path cannot train edge weights.
- The dense social similarity implementation is a likely scaling constraint before adding temporal edge state.

**Open questions / next evidence to collect**

1. Verify the official Ciao `rating_with_timestamp.mat` schema and timestamp units from an authoritative dataset source; identify whether events can be reliably joined to CLDS's processed user/item IDs.
2. Locate a usable interaction timestamp dataset for the intended experiments if Ciao's raw data is unsuitable; record license, preprocessing and temporal coverage.
3. Reconcile the `norm2_adj` normalization behavior with the original paper or authors' implementation before deciding whether to reproduce it exactly or document a correction.
4. Identify and download the intended MARS and KEAT papers by full title, DOI, or author-confirmed reference. Acronyms alone were ambiguous in web searches.
5. Keep methodology decisions separate until the planned design is ready; record each decision and its evidence here when made.

**Environment / reproducibility notes**

- Repository inspection was read-only; no dependencies were installed and no training command was run.
- A graphify code index and Obsidian export were generated in `graphify-out/` during orientation.

### 2026-12-17 — Phase 2 Ciao temporal data preparation

**Scope and decision**

- Verified the original Ciao timestamped ratings and trust files, reconciled raw IDs against CLDS's checked-in preprocessed files, created a separate temporal preprocessing script and generated chronologically split data.
- Decision from the research request: the first T-CLDS implementation is intended to use precomputed temporal edge weights to preserve the sparse graph architecture. No temporal graph weighting has been implemented.
- No CLDS source files were changed and no model training was run.

**Verified source and dataset findings**

- The official [timestamp README](https://www.cse.msu.edu/~tangjili/datasetcode/README_rating_timestamp.txt) confirms `rating_with_timestamp.mat` columns are user ID, product ID, category ID, rating, helpfulness, timestamp, with timestamps in Unix seconds. This resolves the timestamp-schema uncertainty recorded in the initial inspection.
- The raw MATLAB `rating` variable is 284,086 × 6, `int32`, with 7,375 users, 105,114 distinct items, 3,965 distinct timestamp values, and no missing, nonpositive, or non-finite timestamps. The observed dates span 2000-05-30 through 2011-04-12 UTC.
- Raw `trust.mat` has variable `trust`, shape 57,544 × 2, and no trust timestamp. It maps exactly to CLDS `trust.txt` by subtracting one from both endpoints. The provider also lists a separate timestamped trust variant, but it is not part of this selected CLDS input.
- Raw ratings map exactly to CLDS's 284,086 stored interaction rows using raw user ID minus one and ascending-rank mapping of distinct raw item IDs. The stored processed train/test split has 410 user-item pairs in both splits. The checked-in loader does not filter rating values and creates interaction entries from ones; repeated CSR coordinates accumulate multiplicity.
- Rating values include 34 zero ratings. The processed pair multiset preserves all per-pair row counts; 31 zero-rating-only pairs are identifiable as retained, while three zero-rating rows share pairs with other ratings and their individual rating provenance cannot be recovered from CLDS's rating-stripped files.

**Generated data and checks**

- Added `T-CLDS/scripts/prepare_ciao.py`. It fits dense zero-based user/item mappings only on train events; writes mapped `train.csv`, `validation.csv`, `test.csv`, static mapped `trust.txt`, ID maps, boundaries, configuration with input hashes/runtime, and raw-event audit files.
- Base chronological event split: 227,247 train (79.99%), 28,426 validation (10.01%), 28,413 test (10.00%). Timestamps tied at a boundary remain together.
- The model-ready mapped splits contain 227,247 train, 7,205 validation, and 2,835 test events. Validation has 21,198 unseen-entity events (309 unseen users, 12,847 unseen items); test has 25,552 (376 users, 16,632 items). These events are kept in explicit audit files. This is a major cold-start limitation of the requested global-time split plus train-only mappings.
- Held-out repeated pairs (23 validation, 26 test events) are retained in audit files but excluded from targets to avoid leakage. The eligible splits have zero pair overlap. All raw events are accounted for in model splits or audit files.
- The training user mapping covers 1,946 of 2,342 raw trust endpoints and 32,262 of 57,544 trust edges; remaining edges are retained in an unmapped-edge audit file.
- All ten automated validation checks passed: whole-timestamp grouping, per-split chronological order, strict train/validation/test ordering, no held-out pair leakage, valid interaction/trust IDs, complete event accounting, and exact raw-to-original CLDS interaction/trust mapping compatibility.
- Outputs are in `ciao_temporal/`; detailed results are in `research-notes/phase2_ciao_data.md` and `ciao_temporal/validation_report.json`.

**Defense narrative evidence (not a results claim)**

- Evidence supports a concrete motivation: the original CLDS path consumes timestamp-free preprocessed interactions and static two-column trust edges, even though a timestamped Ciao ratings file is available.
- Evidence also exposes a protocol trade-off: a strict global temporal split with train-only ID maps preserves chronology but leaves most late events cold-start and reduces the mapped test set to 2,835 interactions. This limitation must be addressed or explicitly framed before reporting model performance.
- No performance improvement, causal effect, or temporal-model result has been established; those require a separately designed and run evaluation.

**Open follow-up**

1. Decide how the thesis will evaluate the high unseen-user/item share without breaking the no-future-training constraint (for example, report warm-start metrics separately from cold-start coverage; no policy change has been made here).
2. Confirm whether the selected Ciao distribution should intentionally use timestamp-free static trust, despite the provider's separately listed timestamped-trust variant.
3. Keep the 80/10/10 global chronological protocol provisional until the cold-start impact and evaluation population are reviewed.

### 2026-12-17 — Phase 2B temporal evaluation protocol comparison

**Scope and method**

- Compared global chronological 80/10/10, 85/5/10, 90/5/5, and 70/15/15 splits, plus a per-user chronological 80/10/10 diagnostic, using Ciao timestamped ratings and the selected static trust data.
- Compared raw/model-ready counts, warm-start coverage, evaluable users/items, event and unique-pair categories, repeated-event exclusions, train graph sparsity, mapped trust coverage, activity/history and timestamp diagnostics. Equal timestamp groups remain together in every global split; mappings are training-only.
- No model was trained, no model performance was used, no alternative split files were written, and no existing data or `CLDS-original` source was changed.

**Verified observations**

- The global 85/5/10 split yields 4,714 validation and 4,205 test warm-start events, versus 7,205/2,835 for the existing 80/10/10 baseline, 4,216/2,491 for 90/5/5, and 7,710/2,489 for 70/15/15. Its final test interval matches the existing baseline (2010-02-22 through 2011-04-12). Full protocol table and definitions: `research-notes/phase2b_evaluation_protocol.md`, “Global chronological protocol comparison.”
- Baseline 80/10/10 held-out events include 21,198 validation and 25,552 test rows with at least one unseen entity. Evaluable target counts are 7,205/2,835; repeated events excluded are 23/26. Evaluable-user training history and social-link coverage are tabulated in the Phase 2B report.
- The per-user diagnostic has 68.31%/64.55% warm-start coverage, but 99.996% of validation and 99.46% of test raw events occur before at least one later training timestamp. It also splits shared timestamp values across subsets. This confirms it is not suitable as a main strict-temporal protocol.
- All 284,086 events have one of 3,965 observed timestamp values, each at 07:00 UTC; the data supports daily order, not within-day order. User activity duration, inter-event gaps, training-event age relative to cutoff, and annual event/first-observed entity counts are recorded in the report.
- The official data index lists timestamped Ciao rating archives but no timestamped Ciao trust archive. The separate timestamped trust README identifies `epinion_trust_with_timestamp.mat` as Epinions. The existing static Ciao trust mapping remains the compatible choice; no trust data was replaced.

**Decision and limits**

- Evidence-based recommendation for the eventual main evaluation: global chronological 85/5/10 as a compromise favoring a larger warm-start test set while preserving the same final test horizon. This remains a recommendation pending the user's methodology decision; the already generated 80/10/10 dataset remains untouched.
- No performance, causal, or temporal-model claim is supported by this protocol comparison. Alternative split files have not been generated. Before implementation, formally choose the protocol and use a separate output directory if new splits are needed.

### 2026-12-17 — Phase 3 baseline preparation and local verification

- Adopted global chronological 85/5/10 for the first warm-start evaluation. Generated `ciao_temporal_85_5_10/` separately; existing 80/10/10 remains untouched. `ciao_temporal_85_5_10/validation_report.json:63–76` records 241,513 train, 14,160 validation, and 28,413 test raw events. All ten checks passed. Model-ready validation/test contain 4,714/4,205 events for 478/409 users (33.29%/14.80% raw event coverage). This does not measure cold start or establish statistical power.
- Checked the local CLDS PDF (p. 4, Eq. 5) against `CLDS-original/dataloader.py:302–319`. Preserved the source's asymmetric degree scaling, documented the symmetric correction separately, and avoided the original cache-hit assignment error. Verified sparse social counts against dense examples and factored interaction propagation against dense output and gradients; the explicit two-hop matrix failed host/GPU allocation before factoring.
- Ran `T-CLDS/smoke.py` on each full split using Python 3.10.11 / Torch 2.6.0+cu126 / GTX 1660 Ti, dimension 64 and batch 2,048, with two updates per stage and evaluation batch 8. Both branches had finite losses/gradients and the contrastive term activated only at epoch 2,000. Chronological/original peak allocated CUDA memory was 485/563 MiB; maximum schedule estimates of 35.8/32.6 hours are short-step local extrapolations. Evidence: `T-CLDS/outputs/chrono85_factored_smoke.json` and `T-CLDS/outputs/original_factored_smoke.json`.
- Verified chronological checkpoint/resume through `T-CLDS/train.py` with diagnostic overrides: epochs 0–2, stage 2 starts at 1, pause at 1, embeddings 8, batch 65,536. Compared with an uninterrupted control: exact RNG and final ranking metrics, losses within `1e-6`, and only small CUDA tensor differences. Confirmed the reference checkout is clean.
- Added documentation and a Kaggle notebook with an explicit pause and checkpoint workflow. Notebook syntax was checked locally; no upload or remote run occurred. No full training or temporal model changes were made. Next: benchmark actual epoch costs and verify session persistence on Kaggle, then run both frozen baselines. Details and limitations: `research-notes/phase3_baseline.md`.

### 2026-12-17 — Kaggle upload package

- Created `kaggle_upload_ready_20261217/tclds_code.zip` (45,144 bytes) and `ciao_temporal_85_5_10.zip` (4,733,193 bytes). The code bundle excludes `.venv`, graph cache, local outputs, bytecode, and checkpoints. The data bundle contains the model splits, trust file, maps, reports, and audits.
- Added `T-CLDS/KAGGLE_UPLOAD.md` and updated the notebook to extract the two archives safely, run smoke before training, resume from an artifact bundle, and save a downloadable run bundle. Verified archive contents and extraction roots, compiled notebook code cells, and confirmed the expected Kaggle input files are at each archive root.
- The Kaggle MCP connection is present and exposes dataset-file upload and notebook save/run tools, but calls returned `Unauthenticated`. No upload or notebook launch has occurred. Run `/mcp auth kaggle` in the interactive Claude Code prompt before continuing; create private datasets first because no explicit dataset-create tool is exposed.

### 2026-12-17 — Kaggle GPU smoke and initial training output

- User-provided Kaggle smoke output reports a Tesla T4, CUDA device, graph build/load time 5.54 s, graph storage 5,445,784 bytes, 118 steps/epoch, finite gradients in both tested training branches, and validation/test evaluation completing in about 5.4/4.7 s. Peak allocated CUDA memory was 508,869,632 bytes.
- The smoke output includes a NumPy divide-by-zero warning at `dataloader.py:272`. Source inspection confirms this is social-graph degree normalization: zero-degree rows produce infinity, then the code sets infinite inverse degrees to zero at line 273 before building the normalized adjacency. This appears intentionally handled; the warning itself does not establish a failed run.
- PyTorch also reports sparse invariant checks disabled and CSR support in beta. These are framework warnings. No exception or non-finite gradient is shown in the pasted output.
- User-provided training log shows epochs 0–8 completed at roughly 9.9–10.5 seconds each with decreasing reported loss (6.7923 to 6.5750). This is early training output only; no checkpoint choice or final validation result is included. Smoke validation metrics were all zero after only two updates per stage and should not be interpreted as trained-model performance.
- The smoke's 38.52-hour maximum-schedule estimate is explicitly an extrapolation, not a measured full-run duration. The pasted output does not establish whether the training process is still running or what the configured stop/resume plan is.
- Notebook inspection confirms `STOP_AFTER_EPOCH` reads `TCLDS_STOP_AFTER_EPOCH`, which is unset by default. With it unset, the training cell waits for `train.py` to finish its full configured schedule before the following artifact-packaging cell can run. Set the variable before starting the training cell to checkpoint and pause at the requested epoch.

### 2026-12-18 — Kaggle chronological CLDS run completed

- Inspected user-provided `F:/Users/ParadoX/Downloads/results.zip` without executing archive contents. It contains smoke/environment reports, reusable graph caches, `last_checkpoint.pt`, `best_validation.pt`, `training.jsonl`, `config.json`, and `results.json`.
- Saved config: chronological mode, 10,000 configured epochs, batch size 2,048, dimension 64, 3 layers, validation every 10 epochs, patience 30, contrastive stage begins at epoch 2,000, CUDA Tesla T4.
- Training log ends at epoch 2,430 with validation metrics. `results.json` reports 23,854 seconds of training (about 6.63 hours), selected epoch 2,130, and validation NDCG@10 of 0.012331500. These records indicate the training process completed via configured early stopping after 30 stale validation checks, rather than only leaving an incomplete timed-out run.
- Verified the selected epoch against the full validation log: epoch 2,130 is the maximum NDCG@10 entry. The final epoch 2,430 has validation NDCG@10 0.011524931. Test evaluation was run on the selected epoch, consistent with validation-only checkpoint selection.
- Test metrics at the configured K values (10, 20): precision [0.005867971, 0.005012225], recall [0.008297713, 0.019052688], NDCG [0.008694619, 0.010834670], over 409 users and 83,352 candidates. These are one run with seed 2020; no comparison run or uncertainty estimate is included in this archive.

### 2026-12-18 — Phase 4A single-scale temporal weighting

**Scope and method**

- Added optional `none` and `single_decay` interaction graph modes to T-CLDS. Event weight is `exp(-ln(2) * age_days / half_life_days)`, with age measured against the maximum training timestamp only. Repeated user-item events sum in the sparse weighted matrix.
- Kept `UserItemNet` as the positive-sampling, evaluation-mask, and social-similarity support. Weighted graph values feed both interaction propagation scales; existing factored two-hop propagation and social graph behavior are retained. Cache fingerprints include split, mode, and half-life.
- Preserved `CLDS-original/`, `configs/clds_chrono85.json`, and the 2026-12-17 baseline archive. No full local training or temporal model training was run.

**Verified implementation and evidence**

- Added validation-only checkpoint selection, deferred test scoring for temporal trials, selected-checkpoint test evaluation, resume metadata checks, fast-profile minimum fine-tuning, and `validation_curve.csv`. Added full-profile 30/180/365-day configs and four comparable fast configs (FAST-CLDS plus 30/180/365-day variants). Fast uses 32 dimensions, 3 layers, batch 4,096, seed 2020, transition 200, and epochs 0–499; it is a separate screening profile and is not directly comparable to the full baseline.
- `T-CLDS/tests/test_phase4a.py`: 9 tests passed in 2.296 seconds, covering decay and duplicate aggregation, training-only timestamps, none/infinite-half-life equivalence, cache isolation, propagation/support/social graph invariants, both training stages, manually calculated ranking metrics, early stopping, resume across the stage boundary, validation curves, and deferred/selected-checkpoint test evaluation.
- Inspected ranking evaluation: candidate catalog scoring, training-positive masking, and target-split metrics are retained. Validation checkpoint selection uses NDCG@10. Temporal candidate configs disable test scoring; test evaluation is separate after selection.
- From the Phase 3 training file only (241,513 events): median age 1,961 days, maximum age 3,338 days, 1,357 repeated events, 240,156 unique pairs. The 30/180/365-day probes give mean weights 0.010845/0.063027/0.130583 and affect 0.799%/4.552%/8.558% of training events within one half-life. These diagnostics motivate candidates; they do not choose a winner. Full statistics and provenance are in `research-notes/phase4a_temporal_weighting.md`.
- Updated the Kaggle notebook with profile/mode/half-life/stage selection, per-run config generation, a rolling maximum-schedule ETA, an optional three-batch smoke benchmark, validation-only candidate flow, and a separate selected-checkpoint test cell. Created the Phase 4A note; updated README and Kaggle instructions. Prepared the current release archive at `kaggle_upload_phase4a_final_20261218/tclds_phase4a_code_release3.zip` (41,936 bytes), with source, all eleven configs, tests, dependencies, and the final notebook controls. No Kaggle upload or remote execution has occurred.

**Benchmark status and limits**

- A short local full-data CUDA benchmark for batch sizes 2,048/4,096/8,192 was blocked by automatic approval review because smoke steps perform training updates. It was not run and no batch comparison or fast-profile runtime is reported. The notebook now contains a Kaggle T4 benchmark cell that records stage time estimates, propagation timings, validation time, peak allocated memory, and max-schedule estimate without test scoring.
- The prior user-provided full-profile Kaggle baseline remains measured at 23,854 seconds (6.63 hours), early stopping at epoch 2,430 and selected epoch 2,130. This is not a fast-profile estimate.
- Next: update README/Kaggle instructions, prepare a separate Phase 4A Kaggle code package, rerun unit tests after these edits, run the opt-in Kaggle benchmark, then FAST-CLDS before its three temporal candidates. Select on validation NDCG@10 only and evaluate test once for the selected half-life.

### 2026-12-18 — approved short benchmark and revised half-life probes

**Authorization and benchmark method**

- After automatic approval review had blocked the first attempt, the user explicitly approved three local full-data smoke benchmarks on the GTX 1660 Ti, limited to two training updates per stage and with graceful stop on OOM. Ran batch sizes 2,048, 4,096, and 8,192 at embedding dimension 64, 3 layers, seed 2020, stage transition 200, fast-profile 500-update horizon, temporal mode `none`, and validation-only evaluation. No full local schedule was launched; no OOM occurred; test scoring was deferred. Each short run produced zero validation ranking metrics after only four updates, which is diagnostic and not model-performance evidence.
- Environment: Python 3.10.11, Torch 2.6.0+cu126, CUDA 12.6, GTX 1660 Ti (6 GiB). Full training split: 241,513 rows, 7,053 users, 83,352 items.
- Results in `research-notes/phase4a_benchmark_20261218/smoke_b2048.json`, `smoke_b4096.json`, and `smoke_b8192.json`: batch 2,048 has 118 steps/epoch, stage estimates 56.04/80.04 s, warm interaction propagation 54.5/60.0 ms per update, validation 6.34 s, peak allocated 485 MiB, and estimated maximum 500-update schedule 9.84 h. Batch 4,096: 59 steps, 17.76/25.83 s, 32.0/33.8 ms, validation 3.48 s, 485 MiB, 3.17 h. Batch 8,192: 30 steps, 12.15/18.27 s, 34.2/34.9 ms, validation 3.82 s, 485 MiB, 2.23 h. Schedule estimates include sampling plus the second measured update per stage; they are noisy smoke extrapolations, not full-run timings. First run built the graph cache and measured 11.73 s sampling; later cache loads were about 0.15–0.18 s and sampling 5.47–5.79 s. All three fit without OOM.
- Decision: keep dimension 64 in the fast profile; the local benchmark showed no memory pressure and batch 4,096 estimates the maximum screening schedule at 3.17 hours on this local GPU. Keep batch 4,096 for the initial Kaggle profile and measure the Kaggle T4 before launching the schedule.

**Training-only half-life analysis and config change**

- Analyzed only the 241,513 Phase 3 training rows for half-lives 30/180/365/730/1,460 days. Event ESS was 4,981/30,600/64,425/126,865/194,537 (2.06%/12.67%/26.67%/52.53%/80.55% of rows). Weights below 1e-6 were 85.51%/0%/0%/0%/0%; below 1e-3 were 93.14%/55.20%/0%/0%/0%. Detailed event and weighted degree percentiles, coalesced-pair ESS, and graph-normalization comparisons are recorded in `research-notes/phase4a_temporal_weighting.md`.
- Using loader-equivalent float32 normalization, 30 days yields zero `D2` factors for 10,772 item nodes and 12 users due to underflow in `A @ degree(A)`. The median first-order normalized edge coefficient ratios vs `none` are 1.31e-5/0.444/0.815/0.945/0.981 for the five half-lives; normalization can amplify some edges above one. The 30-day probe is numerically pathological and 180 days remains highly suppressive.
- Recommended the three validation-only probes as 365 days (strong), 730 (moderate), and 1,460 (gentle), based on weight distribution and ESS. No winner has been selected; no temporal training or test scoring occurred.
- Updated fast configs S1/S2/S3 to 365/730/1,460 days and 64 dimensions. All four fast configs now match in every other setting, enforced by a new unit test. Added full-profile 730/1,460-day configs; the earlier 30/180-day configs remain unchanged as diagnostics. `CLDS-original/`, the baseline config, baseline outputs, and archives were preserved.
- Re-ran tests: 10 tests passed in 13.001 seconds. All config JSON files parse and the Kaggle notebook code cells compile. No Phase 4B work was started.

### 2026-12-18 — Kaggle fast-profile validation underway

**Verified archive evidence**

- Inspected `F:/Users/ParadoX/Downloads/fast_clds_chrono85.zip` and `F:/Users/ParadoX/Downloads/fast_tclds_s1.zip` as ZIP data only; did not execute archive contents. Both identify the same Phase 3 split (`0579c7e2eefb68cc`) and Tesla T4 environment (Python 3.13.16, Torch 2.11.0+cu130, CUDA 13.0). Both configs use batch 4,096, dimension 64, 3 layers, seed 2020, transition 200, and defer test scoring. The verified config difference is interaction weighting: baseline `none`; S1 `single_decay`, 365 days.
- FAST-CLDS selected epoch 420 with validation NDCG@10 0.0117053093. It reached configured epoch 499; training time reported for the session was 4,662.53 s (77.71 min). Peak allocated CUDA memory was 515,940,864 bytes. `results.json` reports test as null and test evaluation deferred.
- S1 (365 days) selected epoch 260 with validation NDCG@10 0.0106154309. Its validation curve's last row is epoch 360; reported session training time was 2,936.80 s (48.95 min). Peak allocated CUDA memory was 515,940,864 bytes. `results.json` reports test as null and test evaluation deferred.
- On this fast profile and split, S1's best validation NDCG@10 is 0.0010898785 below FAST-CLDS (about 9.31% lower relative to the control). This is an interim validation comparison, not a half-life selection: the 730- and 1,460-day runs are still in progress per user report.
- The Kaggle T4 batch benchmark in FAST-CLDS reports max-schedule estimates of 1.764/1.310/1.089 hours for batches 2,048/4,096/8,192, respectively; peak allocated memory was about 486 MiB at each size. These are short-smoke extrapolations, not measured full training durations.

**Current status and limits**

- User reports that the 730- and 1,460-day candidate runs are still running. Wait for their result archives before comparing the full candidate set. Keep test evaluation deferred until a half-life is selected from validation NDCG@10. No Phase 4B work is started.

### 2026-12-18 — Fast-profile candidate comparison completed

- Inspected `F:/Users/ParadoX/Downloads/fast_tclds_s2.zip` and `fast_tclds_s3.zip` as ZIP data only; no archive contents were executed. Both use the same split ID, Tesla T4, Python/Torch/CUDA runtime, batch 4,096, dimension 64, 3 layers, seed 2020, transition 200, and test-deferred setting as FAST-CLDS and S1. Their only intended config change is half-life 730/1,460 days.
- All four result archives have test=null and `test_evaluation=deferred`. Peak allocated CUDA memory is 515,940,864 bytes for each full run. Best validation results: FAST-CLDS 0.0117053093 at epoch 420; 365-day S1 0.0106154309 at 260; 730-day S2 0.0100813244 at 210; 1,460-day S3 0.0087425463 at 210. S2 and S3 validation curves end at epoch 310. Their session durations were 2,526.42 s and 2,488.52 s, respectively.
- Among the three temporal candidates in this fast profile, 365 days has the highest validation NDCG@10. It is the validation-preferred fast-profile half-life; S2 is 5.03% below S1 and S3 is 17.64% below S1. All three are below the FAST-CLDS control: S1 by 9.31%, S2 by 13.87%, and S3 by 25.31%. This is a one-seed fast-profile comparison without uncertainty estimates and does not establish a general temporal-method improvement or substitute for full-profile validation.
- Next protocol step, if proceeding with the stated selection rule: use the S1 `best_validation.pt` checkpoint for the separate test-evaluation cell once. Do not test-score the other candidates. No Phase 4B work is started.

### 2026-12-18 — Phase 4A-D diagnostic before Phase 4B

- Inspected all four Kaggle ZIPs, logged curves, best/last checkpoints and cached graphs using `T-CLDS/.venv/Scripts/python.exe -I` on CPU, Torch 2.6.0+cu126 and SciPy 1.14.1. Restricted loading of NumPy RNG state needed an explicit local reconstruction mapping. Methods and sources appear in `research-notes/phase4a_diagnostic.md:7–44,121–123`. No optimizer steps, test evaluation, model changes or archive writes. Correction to earlier terminology — 500 epochs at 59 optimizer steps each, up to 29,500 steps.
- `T-CLDS/train.py:242–282` starts validation after training epoch 200. No pre-switch validation or epoch-199 checkpoint survives. S2/S3 initially improved, peaked at 210, then fell 46.7%/26.3% by 310. All temporal runs stopped at ten stale checks. Only total loss was logged. Fixed training-triple BPR probes improved from best to last while validation declined.
- `T-CLDS/model.py:206–225,275–281` inherits the original ordering in `CLDS-original/model.py:201–220,270–276`. Half of 84,636 BCE targets disagree with real/shuffled score origin. Offline logits confirm direction separation. Effect on validation remains untested (`phase4a_diagnostic.md:46–57`).
- Verified exact cache reconstruction, identical social graphs and no zero normalization factors. Under uniform scaling c the first-order operator is invariant and the asymmetric two-hop operator scales by √c. With fixed control parameters the median final item norm fell from 4.547 to 2.103/2.702/3.298. User-relative 365-day median weight rose from .02414 to .47501 on training rows (`phase4a_diagnostic.md:59–103`).
- Proposed only — isolate label alignment on control and S1 before considering a single residual midpoint. Determine whether the validation gap narrows, then check paired seeds. No causal inference from this one seed. Test remains deferred and Phase 4B has not started (`phase4a_diagnostic.md:105–119`).

### 2026-12-18 — Phase 4A-E controlled alignment release

- Checked `papers/CLDS.pdf` pp. 4–5 §§3.5–3.6 and `CLDS-original/model.py:196–220,270–276`. Both real directions are positive and shuffled directions negative under the paper convention. Added optional aligned labels and kept legacy default (`T-CLDS/model.py:98–100,281–291`). No graph changes. Original checkout clean.
- Added fresh validation-only aligned control and 365-day fast configs. Logged component means, first-batch real/shuffled logits by direction, and diagnostic-only pre-training validation with state restoration (`T-CLDS/utils.py:18–49`, `train.py:79–91,270–293`). Stage-two checkpoint selection unchanged.
- Ten CPU fixture tests passed in 6.682 s via isolated unittest discovery with one Torch thread and two test-scoring cases excluded. Exact legacy parity against release 3 on synthetic outputs/loss/gradients for both stages and depths 1–4. Diagnostic on/off runs matched weights, RNG and selection. Existing sparse CSR and social zero-degree warnings remain. See `research-notes/phase4ae_contrastive_alignment.md` for methods, limits and launch instructions.
- Verified `kaggle_upload_phase4ae_20261218/tclds_phase4ae_release1.zip` (25 entries), notebook compilation and setup for both configs. Pending two Kaggle runs from scratch. Compare aligned temporal-minus-control gap with legacy −0.0010898785. No test scoring, full local training or Phase 4B. No claim of improvement.

### 2026-12-19 — Phase 4A-E aligned Kaggle runs completed

- Inspected user-provided `fast_clds_e.zip` and `fast_tclds_e.zip` as ZIP data only; both match split `0579c7e2eefb68cc`, Tesla T4, Python 3.13.16, Torch 2.11.0+cu130, aligned labels, batch 4,096, dimension 64, three layers, seed 2020 and deferred test. No archive contents executed.
- FAST-CLDS-E selected epoch 370 with validation NDCG@10 `0.0109380882`; FAST-TCLDS-E (365d) selected epoch 250 with `0.0109599842`. Both peak allocated CUDA memory `516,648,960` bytes. Runtime was 4,082.76 s and 3,017.21 s. Test is null/deferred in both.
- Aligned temporal-minus-control gap is `+0.0000218960` (0.20% relative to aligned control), versus legacy gap `-0.0010898785`; gap interaction is `+0.0011117744`. Aligned control fell 6.55% versus legacy control, while aligned temporal rose 3.25% versus legacy temporal. This is one fast-profile seed and supports only that label mode materially changes the comparison; it does not prove general improvement.
- Aligned logs show diagnostic pre-training validation only, stage-transition total-loss jumps (6.23→7.31 control; 6.24→7.45 temporal), contrastive loss near 0.51 by epoch 210, and continued BPR decrease. Both aligned runs continued past epoch 210, so the earlier legacy S2/S3 collapse pattern is not universal. Component logs do not establish BCE causality.
- Decision: keep test evaluation deferred and do not start Phase 4B. Run paired-seed replication before making a temporal-improvement claim or selecting a test checkpoint. Full analysis: `research-notes/phase4ae_contrastive_alignment.md`.

### 2026-12-19 — Phase 4B methodology design

- Read local `papers/MARS.pdf` §§3.1–3.5, pp. 3–5 and `papers/KEAT.pdf` methodology/kernel sections, pp. 3–7. MARS facts: log-compressed elapsed time, K exponential rates with per-head normalization, optional user-conditioned modulation, adaptive fusion and residual last-state path; its finite-mixture expressivity and complexity are sequence-encoder results, not CLDS evidence. KEAT facts: Laplacian/RBF/MLP kernels modulate edge-time features in attention scores and messages while leaving node features unchanged; fixed kernels are lightweight, and KEAT does not prescribe CLDS normalization or two-stage contrastive training.
- Proposed a CLDS-specific Phase 4B design in `research-notes/phase4b_methodology.md`: fixed equal mixture of 365/730/1460-day exponentials folded into one sparse weighted adjacency; source-compatible asymmetric `D1 A D1` and factored `D1 A^2 D2`; optional residual floor reserved for a later ablation; global training cutoff as default with user-relative reference as an explicit ablation; unchanged binary support/social graphs and aligned contrastive stage-two objective.
- Recommended minimal validation-only plan: aligned control, aligned 365-day reference, then fixed multi-scale mixture; defer residual α=.5, user-relative and learned/RBF kernels until the first comparison is understood. No implementation, training, test evaluation or Phase 4B experiment has started. Test remains disabled and source-compatible results are preserved.

### 2026-12-19 — Phase 4B M/MR implementation prepared

- Implemented two opt-in temporal graph modes in `T-CLDS/dataloader.py`: `multi_scale` equal 365/730/1460-day global training-cutoff mixture, and `multi_scale_residual` with alpha 0.5. Both preserve binary support/social graphs, source-compatible asymmetric normalization and factored second-order propagation. Cache fingerprints include mode, half-lives and alpha. Train/smoke pass the new parameters without changing the model.
- Added `configs/fast_tclds_m.json` and `fast_tclds_mr.json`, updated the Kaggle notebook for fresh aligned validation-only runs, and packaged `kaggle_upload_phase4b_20261219/tclds_phase4b_release1.zip` (27 entries, SHA-256 `51f415472646a6b6c4cf636562d04127b610d461b9b45d92513c712041df7dba`).
- Read-only checks passed: repeated half-lives equal single-scale weights, alpha=1 equals multi-scale, alpha=.5 is bounded between unweighted and multi-scale, sparse weights are finite, Python and notebook compilation pass. No training, test evaluation, multi-seed replication or Phase 4B result exists yet.

### 2026-12-19 — Phase 4B pre-Kaggle verification

- Corrected smoke indexing and ran a small CPU fixture for unweighted, alpha=0 residual, M and MR. Alpha=0 residual interaction CSR exactly matched unweighted CSR. All four modes produced finite sparse graph values, finite losses and finite gradients in both CLDS stages; reported fixture losses were diagnostic only. Existing 12-test suite passed in 8.279 seconds, including aligned-control/single-scale regression tests. PyTorch sparse CSR and handled social zero-degree warnings remain expected.
- No full local training, test evaluation, source-compatible result replacement or architectural change occurred. Release `kaggle_upload_phase4b_20261219/tclds_phase4b_release1.zip` remains approved for Kaggle.

### 2026-12-19 — CLDS-E primary baseline decision

- Documented the inherited contrastive label mismatch and its provenance in `research-notes/clds_contrastive_label_correction.md`, including repository URL/commit, source and paper anchors, tensor flattening, checkpoint replay, tests, and the one-seed fast-profile findings.
- Decision: from Phase 4B onward, use **CLDS-E** (aligned contrastive supervision) as the primary baseline for temporal comparisons. Preserve **CLDS-Legacy** for source-compatible reproducibility and secondary overall comparison. Do not count label correction as a temporal contribution or attribute its effect to temporal weighting.
- Matched fast references remain CLDS-Legacy `0.0117053`, CLDS-E `0.0109381`, T-CLDS-S Legacy `0.0106154`, and T-CLDS-S Aligned `0.0109600`. A full-profile CLDS-E baseline is required for the final matched evaluation stage. Existing results, implementation and experiments were not modified; no training or test evaluation was launched.

### 2026-12-19 — Phase 4B Kaggle notebook finalized

- Directly updated `T-CLDS/notebooks/phase3_baseline_kaggle.ipynb` so the default run uses `fast_tclds_m.json` and the M/MR profile table explicitly records half-lives `[365, 730, 1460]` and residual alpha values `null` and `0.5`.
- Configuration validation now checks aligned supervision, validation-only execution, fast chrono profile, weighting mode, all half-lives and residual alpha. All seven notebook code cells compile successfully after the edit.
- Created versioned release `kaggle_upload_phase4b_20261219/tclds_phase4b_release2.zip` with the corrected notebook. SHA-256 is `7dd9b774958c65e2ea1c4ac8ae631a72b0c33a31faa0aa92fb4d4636ec933177`. The earlier release1 archive was preserved.

### 2026-12-19 — Kaggle notebook compatibility fix

- A Kaggle M/MR startup log showed successful CUDA/Tesla T4 detection and correct MR profile loading, followed by `KeyError: interaction_half_life_days` in the notebook's informational print. The multi-scale configs intentionally define `interaction_half_lives` instead of the legacy single half-life key.
- Updated the notebook diagnostic print to use `config.get('interaction_half_life_days')`, preserving the configuration and training behavior. Compilation passed.
- Created `kaggle_upload_phase4b_20261219/tclds_phase4b_release3.zip` with the fix. SHA-256 is `89be6703437ed29b9c1e9bbd36b4047ba5c2188497a1970dbda3ec3ca4c9d19d`. The previous archives remain preserved. The failed run stopped before smoke testing or training, so no experiment result was produced.

### 2026-12-19 — Phase 4B M/MR Kaggle validation analysis

- Inspected `F:\Users\ParadoX\Downloads\fast_tclds_m.zip` and `fast_tclds_mr.zip`. Both runs used split `0579c7e2eefb68cc`, seed `2020`, CUDA on a Tesla T4, 7053 users, 83352 items, 241513 training interactions, aligned supervision, fast chrono settings, and deferred test evaluation. No test score was present.
- M (`multi_scale`) selected epoch 230 with validation NDCG@10 `0.0096004993` and stopped at epoch 330 after patience. MR (`multi_scale_residual`, alpha `0.5`) selected epoch 210 with validation NDCG@10 `0.0115912730` and stopped at epoch 310 after patience.
- Relative to the matched fast CLDS-E reference `0.0109381`, MR improved validation NDCG@10 by approximately `5.97%`, while M decreased it by approximately `12.23%`. Relative to the aligned single-scale reference `0.0109600`, MR improved by approximately `5.76%`, while M decreased by approximately `12.40%`. MR exceeded M by `20.74%` on this validation metric.
- Interpretation: MR is the current Phase 4B validation leader and is suitable for a controlled follow-up or final-stage candidate list. M is not supported as the preferred temporal variant by this one-seed fast validation result. These are validation-only findings; no test selection or test evaluation was performed.

### 2026-12-19 — Phase 4B closure and Phase 5 social design

- Decision: accept T-CLDS-MR as the provisional leading temporal interaction configuration. Freeze aligned contrastive supervision, equal 365/730/1460-day multi-scale half-lives, residual alpha `0.5`, source-compatible normalization and the chronological split for the next contribution. Preserve the pure multi-scale M result as experimental evidence and retain CLDS-E as the primary controlled baseline.
- Inspected the existing social integration points in `T-CLDS/dataloader.py:92–95, 219–240, 327–360` and `T-CLDS/model.py:95–170`. The current implementation uses static trust edges, Stage-1 common-item multiplication plus normalized trust with identity, and Stage-2 normalized trust propagation.
- Created `research-notes/phase5_temporal_social_design.md`. The design factorizes social weights into connection indicator, temporal user-preference similarity and an independent optional social-time factor. Ciao uses static trust and training-only interaction timestamps, with missing social timestamps mapped to weight one. Friendship creation timestamps and repeated social-event timestamps are treated as distinct inputs.
- The report specifies pure and residual multi-scale preference similarity, source-compatible normalization, sparse computation, leakage prevention, cache separation, static compatibility tests and proposed ablations. Timestamped social weighting remains unverified until an appropriate dataset is available. No model code was modified, no training was launched and no test evaluation was performed.

### 2026-12-19 — Phase 5 mathematical revision

- **Verified source.** `T-CLDS/dataloader.py:219–221,238–240,327–360` uses interaction row sums including duplicates to scale Stage 1 trust before common-item multiplication and identity addition. Stage 2 uses outgoing trust sums. The new similarity uses distinct support counts separately.
- **Arithmetic check.** Ran `T-CLDS/.venv/Scripts/python.exe -I -` with inline synthetic CSR rows on Windows, Python 3.10.11 and SciPy 1.14.1. Row products matched `9577/27648`, unit-weight `2/3`, empty/disjoint zero and identical recent/historical scores `1` and `3721/9216` within `1e−14`. See `research-notes/phase5_temporal_social_design.md:59–108`. No model or dataset loaded.
- **Revised proposal.** Sections 3–9 supersede the earlier cosine proposal. Keep MR α=0.5 and 365/730/1460 days, max per social preference coordinate and sum for interaction propagation. Apply Q after base weighting and before Stage 1 identity. Compare SP β=1 and SR β=0.5 against existing MR validation NDCG@10 `0.0115913` (lines 270–275). No redundant neutral run or default renormalization.
- **Limits and next questions.** Ciao trust availability at cutoff is unverifiable (lines 74,114). Future timestamped datasets must exclude future relationships and events separately. Does disabling weighting reproduce both original graphs, and does SR retain useful Stage 2 signal on disjoint histories? Graph parity and candidate performance remain untested. Documentation only, no model changes, training, search or test evaluation.


### 2026-12-19 — Phase 5 temporal social implementation and verification

- **Implementation fix and tooling updates.** Wired the existing `_weight_social()` method into `T-CLDS/dataloader.py` `getSocialGraph1()` (line 446, `(self._weight_social(norm_adj.multiply(sim_net)) + sp.eye(self.n_user)).tocsr()`) and `getSocialGraph2()` (line 461, `self._weight_social((d_mat @ self.socialNet @ d_mat).tocsr())`). Interaction weighting (`multi_scale_residual`, `[365, 730, 1460]`, `alpha=0.5`), summation aggregation, aligned supervision, normalization order, and split `0579c7e2eefb68cc` remain unchanged; no post-weighting renormalization was added. Added Phase 5 fields to `T-CLDS/smoke.py` reports (lines 216–224). Updated `T-CLDS/notebooks/phase3_baseline_kaggle.ipynb` to default to `fast_tclds_mr_sp.json`, validate Phase 5 SP/SR (and Phase 4B M/MR) 5-tuple profiles including `social_weighting`/`social_beta`, and guard smoke checks accordingly; all 7 code cells compile cleanly. Updated `T-CLDS/scripts/verify_phase5.py` to support inner/outer archive layouts, assert exact local bitwise parity (`(actual != local_expected).nnz == 0`), and check canonical CSR equality against the Linux Kaggle MR archive within `rtol=1e-6, atol=0` per `phase5_temporal_social_design.md:236`.
- **Verification.** Unit tests (`python -m unittest discover -s tests -v`): **24/24 passed in 4.375 s** (covering all 12 planned checks, `beta=0` parity, Phase 4B invariance, and unchanged Stage 1 self-loops). Config parity verified: `fast_tclds_mr_sp.json` (`pure`, `beta=1.0`) and `fast_tclds_mr_sr.json` (`residual`, `beta=0.5`) match `fast_tclds_mr.json` on all non-social keys with `test_evaluation: false`. `py_compile` passed for all 9 Python scripts.
- **Ciao diagnostics (`verify_phase5.py` vs. `F:\Users\ParadoX\Downloads\fast_tclds_mr.zip`).** `39,594` mapped trust edges, `33,353` zero-overlap (`84.24%`), `social_time_factors == 1.0`, `s_temporal` min `0.0` / median `0.0` / p95 `0.018519` / max `0.159494` / mean `0.002620`, exact `interaction.npz` match, 4 distinct cache dirs. `disabled` and `beta0` matched local `MR` bitwise and the Linux archive within `max_rel=3.07e-7` (S1 `nnz=18,736`, S2 `nnz=39,013`). Pure `SP` pruned S1 to `13,284` (`offdiag_ratio=0.0332`) and S2 to `6,148` (`ratio=0.0108`); residual `SR` retained S1 `18,736` (`offdiag_ratio=0.5104`) and S2 `39,013` (`ratio=0.5018`).
- **Local CUDA smoke checks (GTX 1660 Ti, Python 3.10.11, Torch 2.6.0+cu126, 2 updates/stage, test deferred).** SP (`outputs/phase5_smoke_sp.json`): peak allocated `508,873,216 B`, finite losses/grads (`5`/`9` tensors), contrastive active only at epoch 200, est. max 500-ep `1.39 h`. SR (`outputs/phase5_smoke_sr.json`): peak allocated `509,179,392 B`, finite losses/grads (`5`/`9` tensors), contrastive active only at epoch 200, est. max 500-ep `1.40 h`.
- **Release package.** Built and verified `kaggle_upload_phase5_20261219/tclds_phase5_release1.zip` (`32` entries, `57,241` bytes, SHA-256 `25d54f49104044fe7b8f2340bf3d47ce27795eb119050abc0d41c36d5af3c283`) plus standalone notebook copy. Clean extraction verified; no `.venv/`, `cache/`, `outputs/`, or `__pycache__/`.
- **Limitations and status.** Comparison of SP/SR against `T-CLDS-MR` (`0.0115912730`) measures combined preference-overlap and recency weighting, not an isolated temporal effect (only SP vs. SR isolates `beta`). Static Ciao trust cannot be verified as historically available at cutoff; no social timestamps fabricated. Full implementation report: `research-notes/phase5_temporal_social_implementation.md`. Awaiting user approval before Kaggle training. No full training, hyperparameter search, multi-seed runs, test evaluation, or Phase 6 started.


### 2026-12-19 — Phase 5 T-CLDS-MR-SP Kaggle validation completed (interim)

- Inspected `C:\Users\ParadoX\Downloads\fast_tclds_mr_sp_artifacts.zip` (`105,442,090` bytes, `22` entries) as ZIP data only; no archive contents executed.
- Environment & config verified: Tesla T4, Python `3.13.16`, Torch `2.11.0+cu130`, CUDA `13.0`, NumPy `2.1.3`, pandas `2.3.3`, SciPy `1.16.3`; split `0579c7e2eefb68cc`, seed `2020`, batch `4,096`, dim `64`, `3` layers, `stage2_start_epoch=200`, `eval_interval=10`, `patience=10`, `min_finetune_epochs=100`, aligned supervision, `multi_scale_residual` `[365, 730, 1460]` `alpha=0.5`, `social_weighting="pure"`, `social_beta=1.0`, `time_mode="none"`, `test_evaluation=false` (`test=null`, `deferred`).
- Cached graph verification: `social1.npz` `nnz=13,284` (`float64`), `social2.npz` `nnz=6,148` (`float64`), `interaction.npz` `nnz=480,312` (`float32`), matching local `verify_phase5.py` counts and confirming active SP weighting on Kaggle.
- Validation result: selected **epoch 380** with **NDCG@10 = `0.0127037882`** (NDCG@20 `0.0141394639`, Recall@10 `0.011080`, Precision@10 `0.008159`), verified against `validation_curve.csv`. Training ran epochs `0..480` and stopped after `10` stale checks (`4,128.24 s` / `68.80 min`); peak CUDA allocated `516,342,784` bytes.
- Verified fast-profile validation NDCG@10 deltas: **`+0.0011125152` (`+9.60%`)** vs. matched control `T-CLDS-MR` (`0.0115912730`), **`+0.0017657000` (`+16.14%`)** vs. primary aligned baseline `CLDS-E` (`0.0109380882`), **`+0.0017438040` (`+15.91%`)** vs. aligned 365d `T-CLDS-E` (`0.0109599842`), and **`+0.0009984789` (`+8.53%`)** vs. secondary `CLDS-Legacy` (`0.0117053093`).
- Caveats & next step: interim one-seed validation-only result; `T-CLDS-MR-SR` (`beta=0.5`) is still pending. Comparison against `T-CLDS-MR` measures combined preference-overlap and recency weighting, not an isolated temporal effect (only `SP` vs. `SR` isolates `beta`). Static Ciao trust availability at cutoff remains unverifiable. Test evaluation remains deferred. Not committed yet; awaiting `SR` archive to commit Phase 5 results together on `antigravity`.


### 2026-12-19 — Phase 5 T-CLDS-MR-SR Kaggle validation and SP/SR comparison

- Inspected `C:\Users\ParadoX\Downloads\fast_tclds_mr_sr_artifacts.zip` (`105,644,455` bytes, `22` entries) as ZIP data only; no archive contents executed.
- Environment & config verified: Tesla T4, Python `3.13.16`, Torch `2.11.0+cu130`, CUDA `13.0`, NumPy `2.1.3`, pandas `2.3.3`, SciPy `1.16.3`; split `0579c7e2eefb68cc`, seed `2020`, batch `4,096`, dim `64`, `3` layers, `stage2_start_epoch=200`, `eval_interval=10`, `patience=10`, `min_finetune_epochs=100`, aligned supervision, `multi_scale_residual` `[365, 730, 1460]` `alpha=0.5`, `social_weighting="residual"`, `social_beta=0.5`, `time_mode="none"`, `test_evaluation=false` (`test=null`, `deferred`).
- Cached graph verification: `social1.npz` `nnz=18,736` (`float64`), `social2.npz` `nnz=39,013` (`float64`), `interaction.npz` `nnz=480,312` (`float32`), matching local `verify_phase5.py` counts and confirming active SR weighting on Kaggle.
- Validation result (`T-CLDS-MR-SR`): selected **epoch 380** with **NDCG@10 = `0.0124168444`** (`NDCG@20 = 0.0136450987`, `Recall@10 = 0.012965`, `Precision@10 = 0.008577`), verified against `validation_curve.csv`. Training ran epochs `0..480` and stopped after `10` stale checks (`4,466.34 s` / `74.44 min`); peak CUDA allocated `516,648,960` bytes.
- Verified fast-profile validation NDCG@10 deltas for SR: **`+0.0008255714` (`+7.12%`)** vs. matched control `T-CLDS-MR` (`0.0115912730`), **`+0.0014787562` (`+13.52%`)** vs. primary aligned baseline `CLDS-E` (`0.0109380882`), **`+0.0014568602` (`+13.29%`)** vs. aligned 365d `T-CLDS-E` (`0.0109599842`), and **`+0.0007115351` (`+6.08%`)** vs. secondary `CLDS-Legacy` (`0.0117053093`).
- Isolated `beta` contrast (`SR - SP`): **`-0.0002869438` (`-2.26%` relative to `SP` `0.0127037882`)** on validation NDCG@10 (`NDCG@20`: `0.0136451` vs. `0.0141395`; `Recall@10`: `0.012965` vs. `0.011080`; `Precision@10`: `0.008577` vs. `0.008159`). `T-CLDS-MR-SP` (`beta=1.0`) is the Phase 5 validation NDCG@10 leader.
- Training dynamics: both `SP` and `SR` peaked at epoch `380` and stopped at `480` (vs. `MR` peaking at `210` and stopping at `310`). In Stage 2, `SP`'s contrastive loss (`comp_cl`) remained near `0.6931` at epoch `210` and moved to `0.5988` at epoch `480`, whereas `SR`'s dropped rapidly (`0.5138` at epoch `210` → `0.5065` at epoch `480`).
- Caveats: single-seed (`2020`) fast-profile validation-only screening without uncertainty estimates. Comparison against `T-CLDS-MR` measures combined binary preference-overlap and recency weighting, **not** an isolated temporal effect (isolating temporal recency requires a static binary-cosine ablation). Only `SR - SP` isolates `beta`. Static Ciao trust availability at cutoff remains unverifiable. Test evaluation remains deferred and Phase 6 has not started.