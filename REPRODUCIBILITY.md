# Reproducibility Guide

This document describes the validated software/hardware environments, determinism safeguards, leakage-prevention guarantees, verification commands, and known limitations for **T-CLDS**.

## 1. Environments

### Local pinned environment

Pinned via [`T-CLDS/pyproject.toml`](T-CLDS/pyproject.toml) and `T-CLDS/uv.lock` (CUDA wheel sourced from the official PyTorch `cu126` index):

| Component | Version |
| :--- | :--- |
| Python | 3.10.11 |
| PyTorch | 2.6.0+cu126 |
| CUDA runtime | 12.6 |
| NumPy | 1.26.4 |
| SciPy | 1.14.1 |
| pandas | 2.2.3 |
| scikit-learn | 1.5.2 |
| tqdm | 4.67.1 |
| Validated local GPU | NVIDIA GTX 1660 Ti (6 GiB) |

Install with `uv` (recommended):

```sh
cd T-CLDS
uv venv --python 3.10 .venv
uv sync --frozen
```

Or install with `pip`:

```sh
pip install -r T-CLDS/requirements.txt
```

### Kaggle GPU environment (fast-profile screening)

The Kaggle runs recorded in [`research-notes/PROGRESS.md`](research-notes/PROGRESS.md) used Kaggle's preinstalled runtime:

| Component | Version |
| :--- | :--- |
| GPU | NVIDIA Tesla T4 |
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 |
| CUDA | 13.0 |

Keep the same Python/PyTorch/CUDA runtime and GPU count across pause/resume sessions.

## 2. Determinism, Seeding, and Numerical Notes

- **Default seed:** `seed = 2020`, applied via `utils.set_seed()` across Python, NumPy, and PyTorch RNGs.
- **Full-state checkpointing:** `last_checkpoint.pt` stores model weights, optimizer state, last completed epoch, validation-selection state, and RNG states for `python`, `numpy`, `torch_cpu`, and `torch_cuda`.
- **Diagnostic pre-training validation:** In aligned runs, `train.py:pretrain_validation()` evaluates epoch 0 before training updates while saving and restoring `embedding_user1.weight`, training mode, and all RNG states so diagnostics do not perturb the run.
- **Factored second-order propagation:** Explicitly materializing the two-hop interaction adjacency exceeds local allocation limits on Ciao. As documented in [`T-CLDS/BASELINE_NOTES.md`](T-CLDS/BASELINE_NOTES.md), T-CLDS stores one unnormalized adjacency and applies it twice with the outer degree scaling matrices (`d_mat @ adj2_mat @ d2_mat`, matching `CLDS-original/dataloader.py:302–319`). Factoring changes floating-point summation order, so outputs are numerically equivalent rather than bitwise identical to an unfactored reference.
- **Sparse social similarity:** Common-item counts over trust edges are computed sparsely by summing pairs and counting entries equal to `2`, avoiding dense matrix materialization while preserving the reference rule (including excluding sums greater than `2`).
- **Cache isolation:** Graph caches are namespaced by dataset name, split content fingerprint (`0579c7e2eefb68cc` for `ciao_temporal_85_5_10`), and graph-configuration fingerprint (including weighting mode, half-lives, residual alpha, and social weighting parameters). Reusing `--cache-root` across experiments is safe.

## 3. Data Splitting and Leakage-Prevention Guarantees

All ten automated validation checks passed in [`ciao_temporal_85_5_10/validation_report.json`](ciao_temporal_85_5_10/validation_report.json):

1. Every raw event (284,086 total) is assigned once to the chronological base split.
2. Whole equal-timestamp groups stay together in a single split (no timestamp spans two splits).
3. Each model-ready split is chronologically ordered (`train` < `validation` < `test`).
4. User and item ID mappings are fit **strictly on training events**. Unseen held-out users/items and repeated held-out pairs are excluded from model-ready targets and preserved in `ciao_temporal_85_5_10/audit/`.
5. Eligible splits have **zero** cross-split user-item pair overlap (`train/val: 0`, `train/test: 0`, `val/test: 0`).
6. All trust endpoints are mapped strictly to training user IDs (39,594 mapped edges; 17,950 unmapped edges audited).
7. **Training-only temporal cutoff:** All interaction decay ages are computed relative to the maximum training timestamp (`2009-07-20T07:00:00+00:00`, Unix `1248073200`).
8. **Deferred test evaluation:** Temporal screening configs set `"test_evaluation": false`. Checkpoint selection uses **validation NDCG@10** only; test evaluation is run once afterward via `T-CLDS/evaluate_checkpoint.py`.
9. **Training negatives & evaluation masking:** Negatives are sampled exclusively from items outside a user's training positives; evaluation masks only training positives.
10. **Exact raw-to-CLDS compatibility:** Raw Ciao ratings and trust edges map exactly to the preprocessed CLDS interaction and trust files (`raw_mapping_to_clds_exact: true`, `trust_mapping_to_clds_exact: true`).

## 4. Verification Commands

Run all commands from inside `T-CLDS/`:

### Unit test suite

```sh
python -m unittest discover -s tests
```

Covers:
- `tests/test_phase4a.py`: temporal decay math, duplicate aggregation, training-only timestamps, cache isolation, propagation/support invariants, ranking metrics, early stopping, resume across stage boundary, deferred/selected-checkpoint test evaluation.
- `tests/test_contrastive_alignment.py`: legacy parity vs. aligned contrastive supervision and diagnostic pre-training validation invariance.
- `tests/test_phase5.py`: temporal user-preference social weighting (pure and residual modes), static compatibility, and sparse computation checks.

### Local smoke check

```sh
python smoke.py \
  --data-dir ../ciao_temporal_85_5_10 \
  --cache-root ./cache \
  --report ./outputs/smoke.json \
  --device auto
```

Verifies sparse social similarity and normalization against dense examples, runs two full-data BPR updates in each training stage, confirms finite losses/gradients and contrastive activation at `stage2_start_epoch`, and records peak CUDA memory.

### Phase 5 graph regression script

```sh
python scripts/verify_phase5.py
```

Compares reconstructed Phase 5 social/interaction CSR graphs against an archived `T-CLDS-MR` run (no model training or checkpoint loading required).

## 5. Run Output Artifact Schema

Each training run executed with `train.py --output-dir <dir>` produces:

| File | Description |
| :--- | :--- |
| `config.json` | Fully resolved run configuration, split ID, and graph-config fingerprint |
| `training.jsonl` | Append-only per-epoch loss components and validation logs |
| `validation_curve.csv` | Tabular validation metrics (`precision`, `recall`, `ndcg`) over evaluation epochs |
| `results.json` | Summary metadata, selected epoch, best validation metrics, runtime, and test metrics (`null` when deferred) |
| `best_validation.pt` | Model checkpoint achieving the highest validation NDCG@10 |
| `last_checkpoint.pt` | Full resumable checkpoint (model, optimizer, epoch, selection state, RNG states) |

## 6. Known Warnings and Limitations

- **Expected framework warnings:**
  - PyTorch reports sparse invariant checks disabled and CSR support in beta.
  - NumPy logs a divide-by-zero warning during social-graph degree normalization (`dataloader.py`) for zero-degree rows; infinite inverse degrees are immediately replaced with `0.0` before building the normalized matrix.
- **Static trust graph on Ciao:** Raw `trust.mat` has no edge timestamps, so trust availability at the chronological cutoff cannot be verified from the dataset alone.
- **Single-seed screening status:** Current temporal comparisons use a single seed (`2020`) on the fast screening profile. Paired multi-seed replication and full-profile evaluation (including a full-profile `CLDS-E` baseline) are required before final paper claims.
- **Reference normalization discrepancy:** `CLDS-original/dataloader.py` uses asymmetric second-order scaling `d_mat @ adj2_mat @ d2_mat`, whereas Eq. (5) of the CLDS paper writes symmetric scaling with the higher-order degree matrix. T-CLDS retains the source formula for baseline fidelity; see [`T-CLDS/BASELINE_NOTES.md`](T-CLDS/BASELINE_NOTES.md).
- **Large artifacts excluded from Git:** Trained `.pt` checkpoints, `.npz` graph caches, local `.venv/`, and Kaggle staging bundles are excluded via `.gitignore`.
