# Phase 5 — Temporal Social Similarity Implementation and Verification

## Status and scope

Phase 5 temporal social similarity (`T-CLDS-MR-SP` and `T-CLDS-MR-SR`) is implemented, unit-tested, regression-verified against the archived `T-CLDS-MR` control run on Ciao, smoke-tested locally on CUDA, and packaged for Kaggle validation-only runs.

- No full local training was launched.
- No hyperparameter searches or multi-seed experiments were run.
- No test evaluation was executed (`test_evaluation: false` in both configs).
- Phase 6 has not started.

## 1. Preserved frozen components

All Phase 4B / baseline components remain unchanged:

- **Interaction weighting:** `multi_scale_residual` with equal coefficients across half-lives `[365, 730, 1460]` days and residual `alpha = 0.5`, anchored to the maximum training timestamp only.
- **Interaction propagation aggregation:** Summation of repeated event weights in `_interaction_user_item_matrix()` (`T-CLDS/dataloader.py:387–403`).
- **Interaction normalization:** Source-compatible asymmetric normalization and factored two-hop propagation (`T-CLDS/dataloader.py:81–84, 419–428`).
- **Contrastive supervision:** Aligned label mode (`contrastive_label_mode = "aligned"`).
- **Dataset split:** Global chronological 85/5/10 Ciao split (`ciao_temporal_85_5_10/`, fingerprint `0579c7e2eefb68cc`).
- **Architecture and training objective:** `CLDS` model (`T-CLDS/model.py`), optimizer, schedule, batch size `4096`, embedding dim `64`, `3` layers, `stage2_start_epoch = 200`, `epochs = 499`, seed `2020`, early stopping patience `10` with `min_finetune_epochs = 100`.
- **Social normalization order:** Stage 1 preserves `B1 = (D1 A D1) ⊙ M` (where `D1` uses interaction row sums including duplicates and `M` is the original common-item count) followed by elementwise multiplication by `Q` and identity addition (`(B1 ⊙ Q) + I`). Stage 2 preserves `B2 = D2 A D2` (outgoing trust degrees) followed by elementwise multiplication by `Q` (`B2 ⊙ Q`). No post-weighting renormalization is introduced.

## 2. Implementation summary and fixes made

- **`T-CLDS/dataloader.py`:**
  - Social preference vector computation (`_temporal_similarity`, lines 136–150): computes `g_MR(age)` with `SOCIAL_HALF_LIVES = (365, 730, 1460)` and `SOCIAL_ALPHA = 0.5`, takes the **maximum** weight per `(user, item)` coordinate, and evaluates `s_temporal(u, v) = sum_i(p_ui * p_vi) / sqrt(|I_u| * |I_v|)` sparsely only on observed directed trust edges.
  - Residual multiplier (`social_scores`, lines 325–332): `q_uv = (1 - beta) + beta * s_temporal(u, v)` multiplied by `social_time_factors` (`h_uv = 1.0` when timestamps are unavailable).
  - Independent social modes (`SOCIAL_BETA`, line 133): `disabled` (`beta = 0.0`), `pure` (`beta = 1.0`), `residual` (`beta = 0.5`).
  - Optional social-time factor interface (`_prepare_social_time`, lines 288–323): supports `none`, `creation`, and `activity` independently, filters future-created edges and future social events strictly at the training cutoff, keeps creation and activity semantics separate, and hashes `social_time_factors` plus all social config keys into `graph_config["temporal_social"]` for collision-free caching (while leaving Phase 4 cache hashes unchanged when disabled/default).
  - **Hookup fix completed in this session:** `_weight_social(self, base)` (lines 334–347) was previously uncalled inside `getSocialGraph1()` and `getSocialGraph2()`. Wired it at line 446 (`(self._weight_social(norm_adj.multiply(sim_net)) + sp.eye(self.n_user)).tocsr()`) and line 461 (`self._weight_social((d_mat @ self.socialNet @ d_mat).tocsr())`). This resolved the single pre-existing unit-test failure (`test_original_normalization_then_multiplier_then_identity`).
- **`T-CLDS/smoke.py`:** Added `interaction_half_lives`, `interaction_residual_alpha`, `social_weighting`, `social_beta`, and `social_time_mode` to the JSON smoke report (lines 216–224) so the Kaggle notebook guard can verify social parameters directly.
- **`T-CLDS/scripts/verify_phase5.py`:**
  - Added archive lookup fallback so both outer Kaggle downloads (with `/artifacts/`) and inner `*_artifacts.zip` bundles work cleanly.
  - Added **exact local bitwise parity** checks (`(actual != local_expected).nnz == 0` and `(actual != local_ref).nnz == 0` when `beta == 0`) against the local `disabled` build.
  - Updated cross-platform archived-MR comparison (Linux Kaggle reference vs. Windows local build) to canonicalize CSR rows/indices, verify exact `indptr` and `indices` equality, assert `rtol=1e-6, atol=0` per `research-notes/phase5_temporal_social_design.md:236`, and report `max_abs_err_vs_archive` and `max_rel_err_vs_archive`.
- **`T-CLDS/notebooks/phase3_baseline_kaggle.ipynb`:**
  - Default `CONFIG_NAME` set to `fast_tclds_mr_sp.json` (with `fast_tclds_mr_sr.json` supported in a fresh session).
  - `E_PROFILES` updated to validate 5-tuples `(interaction_mode, half_lives, alpha, social_weighting, social_beta)` for Phase 5 SP/SR (and retained Phase 4B M/MR entries).
  - Runtime validation logs `Social weighting`, `Social beta`, and `Social time mode`.
  - Pre-training smoke guard verifies `social_weighting` and `social_beta` match the expected profile alongside `split_id`, `device == 'cuda'`, `contrastive_label_mode == 'aligned'`, and `test_evaluation == 'deferred'`.
  - All 7 code cells compile cleanly.

## 3. Mathematical deviations check

Zero mathematical deviations from the approved revised design (`research-notes/phase5_temporal_social_design.md`):

- `s_temporal(u, v)` uses max MR event weight per coordinate and original binary interaction counts in `sqrt(|I_u| * |I_v|)`.
- Interaction propagation matrix continues to sum repeated events.
- `q_uv = (1 - beta) + beta * s_temporal(u, v)` with `beta = 1.0` (SP) and `beta = 0.5` (SR).
- Neutral fallback `h_uv = 1.0` when social timestamps are unavailable (no fabricated Ciao timestamps).
- Default Stage 1/Stage 2 normalization order preserved; no post-weighting renormalization.
- **Numerical dtype note:** The archived Kaggle MR `social1.npz` is `float64` (due to `+ sp.eye(n_user)`) and `social2.npz` is `float32`. Applying float64 `Q` in `_weight_social` produces `float64` cached matrices for `sp`/`sr` (`disabled`/`beta0` retain `[float64, float32]`). In PyTorch, `_sparse_tensor()` casts both to `float32` CSR tensors before propagation.

## 4. Verification results (24/24 unit tests + config parity + compilation)

Command: `F:\Thesis\T-CLDS\.venv\Scripts\python.exe -m unittest discover -s F:\Thesis\T-CLDS\tests -v`  
Result: **24/24 passed in 4.375 s** (0 failures, 0 errors).

| Planned / Additional Check | Test / Verification | Result |
| :--- | :--- | :--- |
| 1. Static graph compatibility (`Q = 1`) | `test_static_and_zero_beta` + `verify_phase5.py` | Pass (exact local; `max_rel <= 3.07e-7` vs. Linux archive) |
| 2. Normalization-order (`B1 ⊙ Q + I`, `B2 ⊙ Q`, no renorm) | `test_original_normalization_then_multiplier_then_identity` + `verify_phase5.py` | Pass |
| 3. Similarity and multiplier bounds (`[0, 1]`, `[1-beta, 1]`) | `test_bounds_and_neutral_missing_times` + `verify_phase5.py` | Pass |
| 4. Zero-history and disjoint safety | `test_zero_history_and_disjoint` | Pass |
| 5. All-one recovery of binary cosine | `test_unit_weights_recover_binary_cosine` | Pass |
| 6. Recent vs. historical (`1 > 3721/9216`, weighted cosine stays `1`) | `test_recent_and_historical` | Pass |
| 7. Sparse-reference equivalence (no dense conversion) | `test_sparse_reference` | Pass |
| 8. Repeated-event rule (max for social vs. sum for interaction) | `test_max_vs_sum_and_phase4b` | Pass |
| 9. Leakage test (future edges/events & held-out timestamps) | `test_future_exclusion_and_heldout_invariance` | Pass |
| 10. Social timestamp semantics (creation vs. activity separate) | `test_creation_and_activity_are_separate` | Pass |
| 11. Sparsity and finiteness in both training stages | `test_sparse_finite_both_stages` + `smoke.py` SP/SR | Pass |
| 12. Cache separation across modes, `beta`, half-lives, events, splits | `test_cache_separation` + `verify_phase5.py` (4 distinct caches) | Pass |
| Extra: `beta = 0` reproduces matched `T-CLDS-MR` control | `test_static_and_zero_beta` + `verify_phase5.py` | Pass (exact local parity vs. `disabled`) |
| Extra: Phase 4B modes unaffected | `test_max_vs_sum_and_phase4b` + all Phase 4A/alignment tests | Pass |
| Extra: Stage 1 self-loops unchanged | `test_original_normalization_then_multiplier_then_identity` + `verify_phase5.py` | Pass (`actual.diagonal() == ref.diagonal()`) |
| Extra: Config parity (`SP`/`SR` vs. `MR` on all non-social keys) | Inline JSON assertion script | Pass |
| Extra: Python & notebook syntax compilation | `py_compile` (9 scripts) + notebook `compile()` (7 code cells) | Pass |

Expected framework warnings remain unchanged: PyTorch `Sparse CSR tensor support is in beta state` and NumPy `divide by zero encountered in power` on zero-degree rows (immediately zero-masked via `d_inv[np.isinf(d_inv)] = 0.`).

## 5. Real-data Ciao diagnostics (`verify_phase5.py`)

Command: `F:\Thesis\T-CLDS\.venv\Scripts\python.exe F:\Thesis\T-CLDS\scripts\verify_phase5.py F:\Thesis\ciao_temporal_85_5_10 F:\Users\ParadoX\Downloads\fast_tclds_mr.zip`

- **Split ID:** `0579c7e2eefb68cc` (exact match with archived MR config).
- **Directed mapped trust edges:** `39,594`.
- **Zero-overlap trust edges:** `33,353` (**84.24%** of edges have zero binary training-item overlap).
- **All `social_time_factors`:** identically `1.0`.
- **Exact duplicate/self-loop checks:** zero duplicate `(user, friend)` rows, zero self-loops in `friendNet`.
- **Temporal similarity `s_temporal` distribution:** `min = 0.0`, `p25 = 0.0`, `median = 0.0`, `p75 = 0.0`, `p95 = 0.018519`, `max = 0.159494`, `mean = 0.002620`.
- **Interaction cache regression:** exact match with archived MR `interaction.npz`.
- **Distinct cache directories created:** `4` (`disabled`, `beta0`, `sp`, `sr`).

| Variant | Multiplier `q_uv` (min / median / p95 / max / mean) | Stage 1 `nnz` | Stage 1 `||S1·x||` | S1 ratio vs. MR | S1 off-diag ratio | S1 max abs / rel err vs. archive | Stage 2 `nnz` | Stage 2 `||S2·x||` | S2 ratio vs. MR | S2 max abs / rel err vs. archive |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :--- |
| `disabled` (`beta=0`) | `1.000 / 1.000 / 1.000 / 1.000 / 1.000` | 18,736 | 674.4850 | 1.0000 | 1.0000 | `2.98e-8` / `3.07e-7` | 39,013 | 124.5966 | 1.0000 | `2.98e-8` / `3.02e-7` |
| `beta0` (`pure, beta=0`) | `1.000 / 1.000 / 1.000 / 1.000 / 1.000` | 18,736 | 674.4850 | 1.0000 | 1.0000 | `2.98e-8` / `3.07e-7` | 39,013 | 124.5966 | 1.0000 | `2.98e-8` / `3.02e-7` |
| **`sp` (`pure, beta=1.0`)** | `0.000 / 0.000 / 0.019 / 0.159 / 0.00262` | **13,284** | 672.7392 | 0.9974 | **0.0332** | `3.54e-9` / `3.07e-7` | **6,148** | 1.3425 | **0.0108** | `1.01e-9` / `2.92e-7` |
| **`sr` (`residual, beta=0.5`)** | `0.500 / 0.500 / 0.509 / 0.580 / 0.50131` | **18,736** | 673.2056 | 0.9981 | **0.5104** | `1.67e-8` / `3.07e-7` | **39,013** | 62.5240 | **0.5018** | `1.54e-8` / `3.02e-7` |

**Key diagnostic observation:** Because `84.24%` of Ciao trust edges have zero item overlap and `max(s_temporal) = 0.1595`, pure SP (`beta = 1.0`) prunes **84.2%** of Stage 2 edges (`39,013 → 6,148`) and shrinks Stage 2 propagation magnitude to **1.08%** (Stage 1 off-diagonal magnitude to **3.32%**). Residual SR (`beta = 0.5`) retains **100%** of Stage 1 and Stage 2 nonzeros with off-diagonal propagation magnitude near **50–51%** of MR.

## 6. Local CUDA smoke checks (`smoke.py`)

Hardware/environment: NVIDIA GeForce GTX 1660 Ti (6 GiB), Python `3.10.11`, PyTorch `2.6.0+cu126`, CUDA `12.6`, NumPy `1.26.4`, SciPy `1.14.1`, pandas `2.2.3`. Both runs performed 2 full-data BPR updates per stage (`batch_size = 4096`, `eval_batch_size = 100` from config), validation-only scoring, and deferred test evaluation.

| Run | Report Path | Graph Build (s) | Graph Bytes | Stage 0 Step-1 Loss (BPR / Total) | Stage 200 Step-1 Loss (BPR / Total) | Contrastive Active | Finite Grads (S0 / S200) | Peak Allocated CUDA | Est. Max 500-ep Hours | Test Eval |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| **SP** (`fast_tclds_mr_sp.json`) | `T-CLDS/outputs/phase5_smoke_sp.json` | 5.91 s | 5,139,248 | `0.6811` / `6.8495` | `0.6900` / `7.5523` | `false` / `true` | `5` / `9` tensors | 508,873,216 B (~485 MiB) | 1.39 h | `deferred` (`null`) |
| **SR** (`fast_tclds_mr_sr.json`) | `T-CLDS/outputs/phase5_smoke_sr.json` | 6.44 s | 5,445,784 | `0.6811` / `6.8495` | `0.6900` / `7.5523` | `false` / `true` | `5` / `9` tensors | 509,179,392 B (~486 MiB) | 1.40 h | `deferred` (`null`) |

*Note:* Smoke validation metrics (`ndcg@10 = 0.000296` after 4 updates) are purely diagnostic and not trained-model performance. Schedule hours are short-smoke local extrapolations without early stopping.

## 7. Prepared Kaggle experiments and release archive

- **Release archive:** `F:\Thesis\kaggle_upload_phase5_20261219\tclds_phase5_release1.zip` (gitignored staging folder)
  - **Entries:** `32` files at archive root (code, `pyproject.toml`, `uv.lock`, `requirements.txt`, all `17` configs, `notebooks/phase3_baseline_kaggle.ipynb`, `scripts/verify_phase5.py`, and all `3` test modules).
  - **Size:** `57,241` bytes.
  - **SHA-256:** `25d54f49104044fe7b8f2340bf3d47ce27795eb119050abc0d41c36d5af3c283`.
  - **Integrity check:** Clean extraction verified; zero `.venv/`, `cache/`, `outputs/`, `__pycache__/`, or `.pyc` entries; no unsafe paths.
- **Standalone notebook copy:** `F:\Thesis\kaggle_upload_phase5_20261219\phase3_baseline_kaggle.ipynb`.
- **Matched control:** `T-CLDS-MR` (`fast_tclds_mr.json`), validation NDCG@10 = **`0.0115912730`** (epoch 210, seed `2020`, split `0579c7e2eefb68cc`).
- **Pending Kaggle runs (validation NDCG@10 selection only, test disabled):**
  1. `fast_tclds_mr_sp.json` (`social_weighting = "pure"`, `social_beta = 1.0`).
  2. `fast_tclds_mr_sr.json` (`social_weighting = "residual"`, `social_beta = 0.5`).

## 8. Limitations and interpretive caveats

1. **Confounded overlap + recency contrast against MR:** Comparing `T-CLDS-MR-SP` or `T-CLDS-MR-SR` against `T-CLDS-MR` measures the **combined effect of binary preference-overlap weighting and temporal recency weighting**, **not** an isolated temporal effect. Within this pair, only the `SP` vs. `SR` contrast isolates the residual parameter `beta`.
2. **Static Ciao trust limitation:** Ciao's `trust.mat` has no friendship-creation or social-event timestamps. Historical availability at `T_train` cannot be verified. No social timestamps were fabricated; `h_uv = 1.0` for all edges.
3. **Cross-platform float32 tolerance:** Cached social graphs built on Windows (Python 3.10 / SciPy 1.14.1) match the Linux Kaggle archive (Python 3.13) identically in sparsity/indices and within `max_rel = 3.07e-7` (below the `1e-6` threshold). Local `disabled` and `beta0` graphs match each other bitwise.
4. **Single-seed screening scope:** Both upcoming Kaggle runs use seed `2020` on the fast profile. Any claim of improvement requires paired multi-seed replication and full-profile evaluation before one-shot test scoring.


## 9. Kaggle validation screening results (SP and SR completed)

Both Phase 5 runs executed on Kaggle Tesla T4 GPUs (Python `3.13.16`, PyTorch `2.11.0+cu130`, CUDA `13.0`, NumPy `2.1.3`, pandas `2.3.3`, SciPy `1.16.3`) with identical split (`0579c7e2eefb68cc`), seed (`2020`), fast profile (`batch_size=4096`, `recdim=64`, `layers=3`, `stage2_start_epoch=200`, `eval_interval=10`, `patience=10`, `min_finetune_epochs=100`), frozen `T-CLDS-MR` interaction weighting, aligned contrastive supervision, and deferred test evaluation (`test=null`).

- **Archives inspected (read-only):**
  - `C:\Users\ParadoX\Downloads\fast_tclds_mr_sp_artifacts.zip` (`105,442,090` B, `22` entries)
  - `C:\Users\ParadoX\Downloads\fast_tclds_mr_sr_artifacts.zip` (`105,644,455` B, `22` entries)
- **Cached graph verification on Kaggle (matching local `verify_phase5.py`):**
  - `SP`: `social1.npz` `nnz = 13,284` (`float64`), `social2.npz` `nnz = 6,148` (`float64`), `interaction.npz` `nnz = 480,312` (`float32`).
  - `SR`: `social1.npz` `nnz = 18,736` (`float64`), `social2.npz` `nnz = 39,013` (`float64`), `interaction.npz` `nnz = 480,312` (`float32`).

### Validation comparison (fast profile, aligned supervision, seed 2020)

| Model | `social_weighting` / `beta` | Best Ep (Stop Ep) | Runtime | Peak CUDA | Val NDCG@10 | Val NDCG@20 | Val Rec@10 | Val Prec@10 | Delta vs. `CLDS-E` | Delta vs. `T-CLDS-MR` |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CLDS-E` (primary baseline) | disabled / `0.0` | 370 | 4,082.8 s | 516.6 MB | `0.0109381` | — | — | — | `0.00%` | — |
| `T-CLDS-MR` (matched control) | disabled / `0.0` | 210 (310) | 2,528.7 s | 516.6 MB | `0.0115913` | `0.0134494` | `0.014243` | `0.006904` | `+5.97%` | `0.00%` |
| **`T-CLDS-MR-SR`** | residual / `0.5` | **380 (480)** | 4,466.3 s | 516.6 MB | **`0.0124168`** | `0.0136451` | **`0.012965`** | **`0.008577`** | **`+13.52%`** | **`+7.12%`** |
| **`T-CLDS-MR-SP`** | pure / `1.0` | **380 (480)** | 4,128.2 s | 516.3 MB | **`0.0127038`** | **`0.0141395`** | `0.011080` | `0.008159` | **`+16.14%`** | **`+9.60%`** |

### Isolated `beta` contrast (`SR - SP`)

- **Validation NDCG@10:** `0.0124168444 - 0.0127037882 = -0.0002869438` (**`-2.26%`** relative to `SP`).
- **Validation NDCG@20:** `0.0136451 - 0.0141395` (`SP` higher).
- **Validation Recall@10 / Precision@10:** `0.012965 / 0.008577` (`SR`) vs. `0.011080 / 0.008159` (`SP`) (`SR` higher on both).
- **Stage 2 contrastive-loss dynamics (`comp_cl`):** `SP` kept `comp_cl` near `0.6931` at epoch `210` and declined gradually to `0.5988` at epoch `480`, whereas `SR` dropped rapidly to `0.5138` at epoch `210` and reached `0.5065` at epoch `480`. Both `SP` and `SR` continued improving up to epoch `380` before stopping at `480`, unlike `MR` (peaked at `210`, stopped at `310`).

### Interpretive caveats

1. Both `SP` and `SR` exceed `T-CLDS-MR` on validation NDCG@10 (`+9.60%` and `+7.12%`, respectively), with pure pruning (`SP`, `beta=1.0`) achieving the highest NDCG@10 and NDCG@20 despite keeping only `6,148` Stage 2 edges (`15.8%` of MR).
2. Comparison of `SP` or `SR` against `T-CLDS-MR` measures **combined preference-overlap and recency weighting**, not an isolated temporal effect. A static binary-cosine ablation (`g = 1`) is required to separate overlap filtering from temporal recency.
3. Only the **`SR - SP`** contrast isolates `beta`.
4. These are single-seed (`2020`) fast-profile validation-only results; paired multi-seed replication, full-profile matched baselines (including full-profile `CLDS-E`), and one-shot test evaluation on the final selected model remain pending.
