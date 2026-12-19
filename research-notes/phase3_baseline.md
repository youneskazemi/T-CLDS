# Phase 3 — CLDS baseline preparation and smoke tests

Date: 2026-12-17. This report describes preprocessing, implementation, and diagnostic runs. Neither full baseline has been trained. No temporal weighting, MARS, KEAT, temporal contrastive objective, or temporal BPR was added.

## Chronological protocol

Prepared `ciao_temporal_85_5_10/` separately from the existing `ciao_temporal/` (80/10/10). Timestamp groups were kept intact and IDs were fit on training events. Train ends on 2009-07-20 UTC; validation ends on 2010-02-21 UTC. The ten recorded checks in `ciao_temporal_85_5_10/validation_report.json` passed, including chronology, tie handling, pair separation, ID validity, event accounting, and exact raw-to-reference mapping compatibility.

| Split | Raw events | Model-ready events | Eligible share | Evaluable users | Distinct target items |
|---|---:|---:|---:|---:|---:|
| Train | 241,513 | 241,513 | 100% | — | — |
| Validation | 14,160 | 4,714 | 33.29% | 478 | 3,671 |
| Test | 28,413 | 4,205 | 14.80% | 409 | 3,430 |

Validation excludes 9,434 unseen-entity events and 12 repeats of earlier pairs; test excludes 24,175 unseen-entity events and 33 repeats. The eligible population is usable for the planned warm-start comparisons, not evidence about the full late-event population or cold start. Precision/recall/NDCG are averaged per user; 4,205 test events do not constitute 4,205 independent observations. Use matched seeds and user-level paired intervals before making claims; power for a given effect size is unverified. Trust edges are static, with no verified availability timestamp, so chronological guarantees apply to interactions, not to the trust snapshot.

## Paper versus source

Ma et al., *Neurocomputing* 584 (2024), 127597, DOI `10.1016/j.neucom.2024.127597`. In `papers/CLDS.pdf` p. 4, Eqs. (4)–(5) define the two-hop block adjacency and apply its own inverse-square-root degrees on both sides. `CLDS-original/dataloader.py:302–319` instead computes `d_mat @ adj2 @ d2_mat`. T-CLDS keeps the source formula, not the paper's proposed symmetric form `d2_mat @ adj2 @ d2_mat`. The source's cache-hit assignment can use the first-order graph in place of the second-order graph; T-CLDS evaluates the intended source-formula operator both on build and cache hit.

`T-CLDS/dataloader.py` caches the raw bipartite adjacency `A`; because `adj2 = A²` and `A²·1 = A·(A·1)`, `T-CLDS/model.py` applies two sparse multiplications between the original left/right degree factors. No co-occurrence matrix is materialized. Tiny dense-reference checks passed for normalization and sparse social weights (including repeated counts), and CUDA output and input gradients matched a dense reference on a small graph with an isolated node. This is algebraic equivalence, not bitwise equivalence on full data. Explicit two-hop materialization previously failed locally during host allocation and CUDA backward.

Paper §4.4 (p. 6) specifies Adam, LR 0.001, three layers, dimension 64, 10,000 epochs including early stopping, and α=5. The configs preserve source behavior: seed 2020, batch size 2,048, BPR regularization 0.0001, stage 2 starts at 2,000, and the source loss multiplies the attribute term by 9 (`CLDS-original/utils.py:23`). The paper's α is not substituted into the source loss. The source-style inclusive loop schedules up to 10,001 epochs. The chronological config selects by validation NDCG@10 after stage 2 begins, with patience 30 evaluations, and scores test only after selection; the original two-way control uses the final epoch and likewise never uses test for selection. The original control uses the reference full item catalog and retains the reference overlap of 410 train/test pairs (training positives are masked). Chronological negatives use only train-mapped item IDs and train user histories; neither held-out label set is consulted by the sampler.

## Local verification and resource estimate

Windows 11; Python 3.10.11, PyTorch 2.6.0+cu126, CUDA runtime 12.6, driver 591.86, NumPy 1.26.4, SciPy 1.14.1, pandas 2.2.3. GPU: GTX 1660 Ti (6 GiB). Lock: `T-CLDS/uv.lock` with `pyproject.toml`. Local reports: `T-CLDS/outputs/chrono85_factored_smoke.json` and `T-CLDS/outputs/original_factored_smoke.json`.

For each split ran `python smoke.py --data-dir <split> --cache-root cache --report <report> --device auto --eval-batch-size 8` from the implementation environment. Both completed two optimizer steps at each branch (epochs 0 and 2,000), using embeddings of size 64, three layers, and batch size 2,048. All losses and gradients were finite; contrastive BCE was active only in stage 2. Both evaluation paths ran. Smoke ranking values are diagnostics after a handful of updates, not baseline performance.

| Measure | Original | Chronological |
|---|---:|---:|
| Diagnostic evaluation users (val/test) | — / 6,904 | 478 / 409 |
| Graph tensor storage | 5.39 MiB | 5.19 MiB |
| Peak PyTorch CUDA allocated / reserved | 563 / 700 MiB | 485 / 584 MiB |
| Sampled optimizer batches per epoch | 111 | 118 |
| Estimated stage 1 / 2 seconds per epoch | 8.65 / 12.49 | 9.02 / 13.50 |
| Maximum schedule extrapolation | ~32.6 h | ~35.8 h |

The extrapolation scales the second timed update per stage by sampled batch count, adds measured sampling time, and includes ~801 validation calls for the chronological run plus final test. It excludes most checkpoint I/O and is not an observed full epoch, a Kaggle benchmark, or a full-training VRAM guarantee. GPU peaks are allocator measurements with evaluation batch 8, not total device use. Benchmark actual epoch and evaluation costs on Kaggle first. The short runner verification used the chronological data with diagnostic overrides (8 dimensions, batch 65,536, stage switch at 1, three epochs numbered 0–2). Pausing at epoch 1 and resuming matched the uninterrupted run's epoch, best selection, final test metrics, saved Python/NumPy/Torch RNG states, and losses within `1e-6`. Model and Adam tensors were not bitwise identical on CUDA (max absolute differences `5.96e-8` and `7.28e-12`). The later runs reused the chronological graph cache. `CLDS-original` remained clean.

## Kaggle handoff

Use `T-CLDS/notebooks/phase3_baseline_kaggle.ipynb` and the upload instructions in `T-CLDS/README.md`. Notebook JSON and code cells were checked locally; the notebook has not been run on Kaggle. Attach code and one split, enable GPU, and use `TCLDS_STOP_AFTER_EPOCH` for the first budgeted session. It saves a resumable checkpoint without final test evaluation when paused. Retain the same runtime and GPU count across sessions, and attach the previous cache and checkpoints. Test metrics are reserved for the final run and must not inform scheduling or tuning decisions. No remote upload or full training was performed here.
