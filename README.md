# T-CLDS: Temporal Contrastive Learning Dual-Stage Graph for Social Recommendation

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-31011/)
[![PyTorch 2.6](https://img.shields.io/badge/pytorch-2.6%2Bcu126-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: Active Research](https://img.shields.io/badge/status-active%20research-green.svg)](#verified-results-so-far)

Official research codebase for **T-CLDS**, a reproducible temporal extension of **CLDS** (*Robust Social Recommendation Based on Contrastive Learning and Dual-Stage Graph*, 2024).

> **Note:** This repository contains active thesis/paper research code. Current temporal comparisons are **validation-only, single-seed (`seed=2020`) fast-profile screenings** with test evaluation deferred. See [Verified Results So Far](#verified-results-so-far) and [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for exact scope and limitations.

---

## Overview

The original CLDS implementation consumes timestamp-free, pre-split interaction files and static trust links. T-CLDS extends CLDS systematically while keeping every change isolated, audited, and reproducible:

1. **Strict Global Chronological Protocol (`ciao_temporal_85_5_10`):** Replaces random/static splits with an audited global chronological 85/5/10 split of raw timestamped Ciao ratings, train-only ID mappings, whole-timestamp boundary grouping, zero cross-split pair overlap, and explicit cold-start/duplicate audit files.
2. **Controlled Contrastive Label Alignment (`CLDS-E`):** Identifies and isolates an inherited BCE label-ordering mismatch in the reference contrastive stage while retaining `legacy` mode for exact reproduction. `CLDS-E` serves as the primary controlled baseline for temporal comparisons; label correction is never counted as a temporal gain.
3. **Multi-Scale Residual Temporal Interaction Weighting (`T-CLDS-MR`):** Replaces unweighted interactions with a fixed equal mixture of exponential decay kernels across half-lives **365, 730, and 1,460 days** relative strictly to the maximum training timestamp, blended with an unweighted residual floor ($\alpha = 0.5$) inside the sparse factored adjacency (`multi_scale_residual`).
4. **Factorized Temporal Social Weighting (`T-CLDS-MR-SP` / `T-CLDS-MR-SR`):** Weights static trust edges by temporally weighted user-preference similarity in pure ($\beta = 1.0$) and residual ($\beta = 0.5$) modes while preserving sparse computation and exact compatibility when weighting is disabled.

---

## Repository Structure

```text
T-CLDS/
├── T-CLDS/                       # Core PyTorch implementation, scripts, configs, and tests
│   ├── configs/                  # 17 JSON experiment configs (original, full, fast, ablations)
│   ├── notebooks/                # Kaggle GPU notebook (phase3_baseline_kaggle.ipynb)
│   ├── scripts/                  # prepare_ciao.py, verify_phase5.py
│   ├── tests/                    # Unit tests (Phase 4A, alignment, Phase 5)
│   ├── dataloader.py             # Sparse graph construction, caching, temporal weighting
│   ├── model.py                  # Dual-stage CLDS / T-CLDS model
│   ├── Procedure.py              # Training and top-K ranking evaluation loops
│   ├── train.py                  # Training runner with validation selection & full-state resume
│   ├── evaluate_checkpoint.py    # One-shot test evaluation for validation-selected checkpoints
│   ├── smoke.py                  # Sparse-equivalence & two-step GPU smoke check
│   ├── utils.py                  # Seeding, metrics, and helpers
│   ├── pyproject.toml            # Pinned Python 3.10 + PyTorch 2.6+cu126 dependencies
│   ├── uv.lock                   # Locked dependency graph
│   ├── requirements.txt          # Pip dependency list
│   ├── README.md                 # Module-level baseline & Kaggle instructions
│   ├── BASELINE_NOTES.md         # Normalization, sparse similarity, and cache notes
│   └── KAGGLE_UPLOAD.md          # Kaggle GPU upload and resume guide
├── ciao_temporal_85_5_10/        # Primary global chronological 85/5/10 dataset + audits
├── ciao_temporal/                # Provisional 80/10/10 chronological split + audits
├── research-notes/               # Append-only progress log & phase design/analysis reports
├── phase9b_l40s_release/upload/   # University L40S deployment candidate (separate source/data archives)
├── ara/                          # Structured research artifact (claims, tables, trace)
├── TCLDS_presentation_source/    # Interactive presentation source (node_modules excluded)
├── REPRODUCIBILITY.md            # Environments, determinism, leakage guarantees, warnings
├── CITATION.cff                  # GitHub citation metadata
├── LICENSE                       # MIT License
├── .gitattributes                # Cross-platform LF/binary rules
└── .gitignore                    # Excludes venvs, caches, checkpoints, PDFs, local tooling
```

---

## Installation

### Option A: `uv` (recommended, pinned CUDA 12.6 environment)

```sh
cd T-CLDS
uv venv --python 3.10 .venv
uv sync --frozen
```

### Option B: `pip`

```sh
pip install -r T-CLDS/requirements.txt
```

The validated local setup uses **Python 3.10.11**, **PyTorch 2.6.0+cu126**, **CUDA 12.6**, **NumPy 1.26.4**, **SciPy 1.14.1**, **pandas 2.2.3**, **scikit-learn 1.5.2**, and **tqdm 4.67.1**. Runs auto-detect CUDA and fall back to CPU when unavailable.

---

## Dataset & Chronological Split (`ciao_temporal_85_5_10`)

The raw Ciao rating archive (`rating_with_timestamp.mat`, 284,086 × 6) and static trust graph (`trust.mat`, 57,544 × 2) originate from the [Jiliang Tang trust dataset repository](https://web3.cse.msu.edu/~tangjili/trust.html) (timestamps in Unix seconds per the official README).

| Split | Date Span (UTC) | Raw Events | Model-Ready Events | Users | Items |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Train (85%)** | `2000-05-30` – `2009-07-20` | 241,513 | 241,513 | 7,053 | 83,352 |
| **Validation (5%)** | `2009-07-21` – `2010-02-21` | 14,160 | 4,714 | 478 | 3,671 |
| **Test (10%)** | `2010-02-22` – `2011-04-12` | 28,413 | 4,205 | 409 | 3,430 |
| **Total** | `2000-05-30` – `2011-04-12` | **284,086** | 250,432 | — | — |

- **Mapped static trust edges (train users only):** 39,594 mapped / 57,544 raw (2,085 / 2,342 endpoints; 17,950 unmapped edges recorded in `audit/`).
- **Split fingerprint:** `0579c7e2eefb68cc` (zero cross-split pair overlap; all 10 automated checks passed in [`ciao_temporal_85_5_10/validation_report.json`](ciao_temporal_85_5_10/validation_report.json)).
- **Cold-start accounting:** 9,434 validation and 24,175 test unseen-entity events (plus 12 and 33 held-out repeated pairs) are preserved in `ciao_temporal_85_5_10/audit/`.

To regenerate the split from raw files:

```sh
cd T-CLDS
python scripts/prepare_ciao.py \
  --ratings <ratings.mat> \
  --trust <trust.mat> \
  --preprocessed <original-ciao-preprocessed-dir> \
  --output <new-ciao-temporal-85-5-10-dir> \
  --train-fraction 0.85 \
  --validation-fraction 0.05
```

---

## Quick Start

Run commands from inside `T-CLDS/`:

### 1. Run unit tests

```sh
python -m unittest discover -s tests
```

### 2. Run a short smoke check

```sh
python smoke.py \
  --data-dir ../ciao_temporal_85_5_10 \
  --cache-root ./cache \
  --report ./outputs/smoke.json \
  --device auto
```

### 3. Train a model

```sh
python train.py \
  --config configs/fast_tclds_mr.json \
  --data-dir ../ciao_temporal_85_5_10 \
  --cache-root ./cache \
  --output-dir ./outputs/fast_tclds_mr \
  --device auto
```

### 4. Pause & resume from checkpoint

Use `--stop-after-epoch <N>` to pause cleanly, then resume with both checkpoint files (after validation has produced a best checkpoint):

```sh
python train.py \
  --config configs/clds_chrono85.json \
  --data-dir ../ciao_temporal_85_5_10 \
  --cache-root ./cache \
  --output-dir ./outputs/clds_chrono85 \
  --device auto \
  --resume ./outputs/clds_chrono85/last_checkpoint.pt \
  --best-checkpoint ./outputs/clds_chrono85/best_validation.pt
```

### 5. One-shot test evaluation (after model selection)

```sh
python evaluate_checkpoint.py \
  --config configs/fast_tclds_mr.json \
  --data-dir ../ciao_temporal_85_5_10 \
  --cache-root ./cache \
  --checkpoint ./outputs/fast_tclds_mr/best_validation.pt \
  --output ./outputs/fast_tclds_mr/test_eval.json \
  --device auto
```

### 6. Kaggle GPU workflow

See [`T-CLDS/KAGGLE_UPLOAD.md`](T-CLDS/KAGGLE_UPLOAD.md) and [`T-CLDS/notebooks/phase3_baseline_kaggle.ipynb`](T-CLDS/notebooks/phase3_baseline_kaggle.ipynb) for smoke-first execution, artifact bundling, and session resume on Kaggle Tesla T4 GPUs.

### 7. University L40S deployment candidate

The locally verified, separated deployment upload is [`phase9b_l40s_release/upload/`](phase9b_l40s_release/upload/). It contains `source.zip`, separate Ciao and Epinions dataset archives, and `SHA256SUMS`. See its `START_HERE.md` and `OPERATIONS.md` for the gated VPN/SSH workflow, hardware preflight, benchmark and recovery procedures. The package is a deployment candidate; L40S/Linux compatibility and runtime remain unverified until the university server is available. The queue is single-GPU and approval-bound. Do not start a manifest or test evaluation without separate approval.

Current seed-2020 Epinions and Ciao values are fast-profile validation results only; they are not final test results. Phase 8E multi-seed Epinions runs remain postponed due to Kaggle quota constraints. The frozen architecture and configuration remain unchanged.

---

## Experiment Configurations

All 17 configurations live under [`T-CLDS/configs/`](T-CLDS/configs/):

| Config | Mode / Profile | Epochs / Batch / Dim | Stage 2 Start | Labels | Interaction Weighting | Social Weighting | Test Eval |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| `clds_original.json` | original / full | 10,000 / 2,048 / 64 | 2,000 | legacy | none | static | final epoch |
| `clds_chrono85.json` | chrono / full | 10,000 / 2,048 / 64 | 2,000 | legacy | none | static | after val selection |
| `clds_chrono85_decay30.json` | chrono / full | 10,000 / 2,048 / 64 | 2,000 | legacy | `single_decay` (30d, diag.) | static | deferred |
| `clds_chrono85_decay180.json` | chrono / full | 10,000 / 2,048 / 64 | 2,000 | legacy | `single_decay` (180d, diag.) | static | deferred |
| `clds_chrono85_decay365.json` | chrono / full | 10,000 / 2,048 / 64 | 2,000 | legacy | `single_decay` (365d) | static | deferred |
| `clds_chrono85_decay730.json` | chrono / full | 10,000 / 2,048 / 64 | 2,000 | legacy | `single_decay` (730d) | static | deferred |
| `clds_chrono85_decay1460.json` | chrono / full | 10,000 / 2,048 / 64 | 2,000 | legacy | `single_decay` (1,460d) | static | deferred |
| `fast_clds_chrono85.json` | chrono / fast | 499 / 4,096 / 64 | 200 | legacy | none | static | deferred |
| `fast_tclds_s1.json` | chrono / fast | 499 / 4,096 / 64 | 200 | legacy | `single_decay` (365d) | static | deferred |
| `fast_tclds_s2.json` | chrono / fast | 499 / 4,096 / 64 | 200 | legacy | `single_decay` (730d) | static | deferred |
| `fast_tclds_s3.json` | chrono / fast | 499 / 4,096 / 64 | 200 | legacy | `single_decay` (1,460d) | static | deferred |
| `fast_clds_e.json` | chrono / fast | 499 / 4,096 / 64 | 200 | aligned | none | static | deferred |
| `fast_tclds_e.json` | chrono / fast | 499 / 4,096 / 64 | 200 | aligned | `single_decay` (365d) | static | deferred |
| `fast_tclds_m.json` | chrono / fast | 499 / 4,096 / 64 | 200 | aligned | `multi_scale` (365/730/1,460d) | static | deferred |
| `fast_tclds_mr.json` | chrono / fast | 499 / 4,096 / 64 | 200 | aligned | `multi_scale_residual` ($\alpha=0.5$) | static | deferred |
| `fast_tclds_mr_sp.json` | chrono / fast | 499 / 4,096 / 64 | 200 | aligned | `multi_scale_residual` ($\alpha=0.5$) | pure ($\beta=1.0$) | deferred |
| `fast_tclds_mr_sr.json` | chrono / fast | 499 / 4,096 / 64 | 200 | aligned | `multi_scale_residual` ($\alpha=0.5$) | residual ($\beta=0.5$) | deferred |

---

## Verified Results So Far

All numbers below are taken directly from [`research-notes/PROGRESS.md`](research-notes/PROGRESS.md). **Do not compare fast-profile screening metrics directly against the full-profile baseline.**

### Table 1: Fast-Profile Validation Screening (Chronological 85/5/10, Seed 2020, Test Deferred)

Settings: `dim=64`, `layers=3`, `batch_size=4096`, `stage2_start_epoch=200`, `epochs=499`, Tesla T4 GPU.

| Model | Config | Contrastive Labels | Best Epoch | Val NDCG@10 | Delta vs. Primary Baseline (`CLDS-E`) | Status |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `CLDS-Legacy` | `fast_clds_chrono85.json` | legacy | 420 | `0.0117053` | — (secondary ref.) | Completed |
| `T-CLDS-S1` (365d) | `fast_tclds_s1.json` | legacy | 260 | `0.0106154` | — (legacy trial) | Completed |
| `T-CLDS-S2` (730d) | `fast_tclds_s2.json` | legacy | 210 | `0.0100813` | — (legacy trial) | Completed |
| `T-CLDS-S3` (1,460d) | `fast_tclds_s3.json` | legacy | 210 | `0.0087425` | — (legacy trial) | Completed |
| **`CLDS-E` (primary baseline)** | `fast_clds_e.json` | **aligned** | 370 | **`0.0109381`** | **0.00%** | Completed |
| `T-CLDS-E` (365d) | `fast_tclds_e.json` | aligned | 250 | `0.0109600` | +0.20% | Completed |
| `T-CLDS-M` (multi-scale) | `fast_tclds_m.json` | aligned | 230 | `0.0096005` | −12.23% | Completed |
| **`T-CLDS-MR` ($\alpha=0.5$)** | `fast_tclds_mr.json` | **aligned** | 210 | **`0.0115913`** | **+5.97%** | Completed |
| `T-CLDS-MR-SP` ($\beta=1.0$) | `fast_tclds_mr_sp.json` | aligned | 380 | **`0.0127038`** | **+16.14%** (+9.60% vs. MR) | Completed |
| `T-CLDS-MR-SR` ($\beta=0.5$) | `fast_tclds_mr_sr.json` | aligned | 380 | `0.0124168` | +13.52% (+7.12% vs. MR) | Completed |

### Table 2: Full-Profile Chronological Baseline Reference (`clds_chrono85.json`)

Settings: `legacy` labels, `seed=2020`, `dim=64`, `layers=3`, `batch_size=2048`, `stage2_start_epoch=2000`, Tesla T4 GPU. Early stopped at epoch 2,430 (~6.63 h); checkpoint selected at **epoch 2,130** by validation NDCG@10 (`0.0123315`).

| Split (users / candidates) | Precision@10 | Precision@20 | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Test** (409 / 83,352) | `0.0058680` | `0.0050122` | `0.0082977` | `0.0190527` | `0.0086946` | `0.0108347` |

> **Scope note:** These are single-seed (`2020`) results without uncertainty estimates. Final claims require paired multi-seed replication, full-profile `CLDS-E` baseline training, and one-shot test evaluation on the final selected model.

---

## Documentation & Research Provenance

- [REPRODUCIBILITY.md](REPRODUCIBILITY.md) — environments, determinism, leakage checks, and known warnings.
- [T-CLDS/README.md](T-CLDS/README.md) — baseline reproduction & Kaggle execution guide.
- [T-CLDS/BASELINE_NOTES.md](T-CLDS/BASELINE_NOTES.md) — normalization formula check, sparse similarity, and cache layout.
- [T-CLDS/KAGGLE_UPLOAD.md](T-CLDS/KAGGLE_UPLOAD.md) — Kaggle GPU packaging and resume workflow.
- [research-notes/PROGRESS.md](research-notes/PROGRESS.md) — full chronological provenance log separating verified facts, hypotheses, and design decisions.
- Phase design & analysis reports: [Phase 2 Data](research-notes/phase2_ciao_data.md), [Phase 2B Protocol](research-notes/phase2b_evaluation_protocol.md), [Phase 3 Baseline](research-notes/phase3_baseline.md), [Phase 4A Weighting](research-notes/phase4a_temporal_weighting.md), [Phase 4A Diagnostic](research-notes/phase4a_diagnostic.md), [Contrastive Label Correction](research-notes/clds_contrastive_label_correction.md), [Phase 4A-E Alignment](research-notes/phase4ae_contrastive_alignment.md), [Phase 4B Methodology](research-notes/phase4b_methodology.md), [Phase 5 Social Design](research-notes/phase5_temporal_social_design.md).

---

## Citation & Acknowledgments

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff) (supported natively by GitHub's *Cite this repository* button).

```bibtex
@software{kazemi2026tclds,
  author  = {Kazemi, Younes},
  title   = {T-CLDS: Temporal Contrastive Learning Dual-Stage Graph for Social Recommendation},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/youneskazemi/T-CLDS},
  note    = {Update URL and DOI upon paper publication.}
}
```

### Acknowledgments

This codebase builds upon the reference implementation of CLDS ([`mgf9505/CLDS-master`](https://github.com/mgf9505/CLDS-master), commit `5dd936e16450e7513f109d0826d13b2e46714ce9`) and uses the public timestamped Ciao dataset published by Jiliang Tang et al. (`https://web3.cse.msu.edu/~tangjili/trust.html`).

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Younes Kazemi.
