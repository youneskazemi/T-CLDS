# T-CLDS baseline reproduction

This working copy reproduces the original CLDS model behavior under `T-CLDS/`. The reference checkout under `CLDS-original/` is read-only. Timestamps are retained in the chronological split dataframes and are not used in graph construction or weighting.

## Local Python/CUDA environment

The validated local setup uses Python 3.10.11, PyTorch 2.6.0+cu126, CUDA runtime 12.6, NumPy 1.26.4, SciPy 1.14.1, pandas 2.2.3, and scikit-learn 1.5.2. `pyproject.toml` and `uv.lock` pin the environment; the CUDA wheel comes from the official PyTorch cu126 index. Create/synchronize an environment with:

```sh
uv venv --python 3.10 .venv
uv sync --frozen
```

The local environment auto-detects CUDA. The same runner falls back to CPU when no CUDA device is available, unless a CUDA device is explicitly requested.

## Prepare the 85/5/10 dataset

The existing preprocessing script accepts paths and split fractions rather than embedding machine-specific locations. Run it from any working directory, passing the locations for the raw ratings, static trust, original preprocessed files, and new output directory:

```sh
python scripts/prepare_ciao.py \
  --ratings <ratings.mat> \
  --trust <trust.mat> \
  --preprocessed <original-ciao-preprocessed-dir> \
  --output <new-ciao-temporal-85-5-10-dir> \
  --train-fraction 0.85 \
  --validation-fraction 0.05
```

It refuses to write into a non-empty output directory. Reports, boundaries, configuration, ID maps, and audits are written inside that selected output directory.

## Short local smoke

```sh
python smoke.py \
  --data-dir <ciao-temporal-85-5-10-dir> \
  --cache-root <cache-dir> \
  --report <smoke-report.json> \
  --device auto
```

The smoke checks sparse social similarity and graph normalization against dense examples, then runs two full-data BPR updates in each stage. It checks finite losses and gradients, contrastive activation, and validation evaluation; test evaluation follows the config and is disabled for temporal tuning. It records CUDA peak memory and extrapolates runtime from the second update in each stage; this is not a full-epoch benchmark.

## Training configurations

- `configs/clds_original.json`: original Ciao train/test split, reference model defaults, no validation-based selection, one final test evaluation after the fixed schedule.
- `configs/clds_chrono85.json`: global chronological 85/5/10, same model settings, validation NDCG@10 selects the checkpoint, and test is evaluated once after selection.
- `configs/clds_chrono85_decay365.json`, `...decay730.json`, and `...decay1460.json`: recommended full-profile single-decay candidates with test evaluation deferred. The earlier 30/180-day configs remain diagnostic only.
- `configs/fast_clds_chrono85.json` and `configs/fast_tclds_s1.json` through `fast_tclds_s3.json`: separate fast screening profile (dimension 64, batch 4,096, 500 updates, stage transition 200), with temporal candidates at 365/730/1,460 days. The four configs share every setting except interaction weighting; temporal configs defer test scoring. Do not compare fast-profile metrics directly with the full-profile baseline.

Phase 4A interaction weighting is configured with `interaction_weight_mode` (`none` or `single_decay`) and `interaction_half_life_days`. For `single_decay`, training-event weights use the training-only timestamp cutoff, repeated user-item events sum, and social graphs plus positive-sampling/evaluation support remain unchanged. See [research-notes/phase4a_temporal_weighting.md](../research-notes/phase4a_temporal_weighting.md) for implementation checks, training-only half-life diagnostics, experiment protocol, and benchmark status.

Inputs and all output/cache/checkpoint locations are passed as CLI paths. Example chronological run:

```sh
python train.py \
  --config configs/clds_chrono85.json \
  --data-dir <ciao-temporal-85-5-10-dir> \
  --cache-root <cache-dir> \
  --output-dir <run-output-dir> \
  --device auto
```

Training negatives use training positives only. Chronological dimensions and candidate items come from the training mapping. Evaluation scores the candidate catalog, masks only training positives, and evaluates the split targets. Unseen entities remain outside the model-ready splits and are reported by preprocessing audits.

Each run stores its resolved `config.json`, append-only `training.jsonl`, validation records, `results.json`, `last_checkpoint.pt` and (for validation-selected runs) `best_validation.pt`. The resumable checkpoint stores model and optimizer state, last completed epoch, selection state, and Python, NumPy, PyTorch CPU, and CUDA RNG state. Resume with both checkpoint files when validation selection has already produced a best checkpoint:

```sh
python train.py --config configs/clds_chrono85.json \
  --data-dir <ciao-temporal-85-5-10-dir> --cache-root <cache-dir> \
  --output-dir <run-output-dir> --device auto \
  --resume <last_checkpoint.pt> --best-checkpoint <best_validation.pt>
```

Graph cache directories are namespaced by dataset name, split content fingerprint, and graph-configuration fingerprint. Reusing the same cache root across sessions is safe; distinct splits/configurations do not share graph files.

## Kaggle GPU workflow

See [KAGGLE_UPLOAD.md](KAGGLE_UPLOAD.md) for ready-to-upload archives, Kaggle UI steps, smoke-first instructions, and resume setup.

1. Upload the contents of `T-CLDS/` as a Kaggle Dataset, excluding `.venv/`, `cache/`, `outputs/`, and local run artifacts. Keep `pyproject.toml`, `uv.lock`, source files, configs, and the notebook.
2. Upload `ciao_temporal_85_5_10/` as a separate Kaggle Dataset. Keep `train.csv`, `validation.csv`, `test.csv`, `trust.txt`, `configuration.json`, `split_boundaries.json`, `validation_report.json`, the ID maps, and audit directory.
3. Create a Kaggle Notebook from `notebooks/phase3_baseline_kaggle.ipynb`, attach both datasets as inputs, and enable a GPU accelerator. The notebook detects CUDA automatically and records Python, PyTorch, CUDA, and GPU information. No Kaggle API credentials or network access are required to run it.
4. Set the notebook's code and data mount variables to the attached Kaggle input directories. For the original-split control, attach a dataset containing CLDS's original `train_set.txt`, `test_set.txt`, and `trust.txt`, then choose `configs/clds_original.json`.
5. Start with a short budget: set `TCLDS_STOP_AFTER_EPOCH` (CLI: `--stop-after-epoch`) to pause at a planned epoch, save state, and skip final test scoring. Leave the schedule in the config unchanged between sessions. The notebook copies outputs and caches under `/kaggle/working/tclds/artifacts/` by default and creates `tclds_artifacts.zip`. Save the output and attach it in the next session; set `TCLDS_RESUME`, `TCLDS_BEST_CHECKPOINT` (after validation has selected a model), and `TCLDS_CACHE_INPUT_DIR`. Restore prior logs by copying the prior run directory into the writable output tree before resuming, or retain each session's log separately.

The notebook uses and records Kaggle's installed runtime by default, not the local lock. Keep the same runtime and GPU count across resume sessions. For the pinned stack, install the provided lock with Python 3.10 in a writable environment first. No remote execution has been verified; measure actual epoch times on the selected accelerator before budgeting a full run.

## Reproduction notes

The paper's Eq. 5 normalization and the source's `d_mat @ adj2 @ d2_mat` expression differ. This implementation preserves the source formula; the symmetric correction is a proposal only. The original source can assign the first-order cache to the second-order graph. This copy stores one unnormalized adjacency and applies it twice for second-order propagation, so cache hits and fresh builds use the same operator. Factoring changes floating-point summation order; it is not a bitwise reproduction. See `BASELINE_NOTES.md` for evidence and limitations.
