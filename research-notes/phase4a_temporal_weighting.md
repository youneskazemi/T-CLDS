# Phase 4A — single-scale temporal interaction weighting

**Date:** 2026-12-18  
**Scope:** Add an optional single-scale interaction graph weighting mode to T-CLDS while preserving the original CLDS checkout, frozen baseline, and prior results. No Phase 4B or multi-scale temporal method is included.

## Method and implementation

For each training event \((u,i,t)\), `single_decay` uses

\[
w_{ui,t}=\exp\left(-\ln(2)\frac{t_{\max}^{train}-t}{86400h}\right)
=2^{-\mathrm{ageDays}/h},\qquad
\mathrm{ageDays}=\frac{t_{\max}^{train}-t}{86400},
\]

where `h` is `interaction_half_life_days` and the cutoff is the maximum timestamp in the training split only. Repeated user-item events are summed by sparse CSR construction. `none` returns the existing unweighted support; infinite half-life gives weight one to every event and reproduces baseline adjacency including duplicate multiplicity.

The weighted adjacency is separate from `UserItemNet`, which still defines positive-sampling support, train-positive evaluation masking, and the interaction input for social similarity. Both interaction propagation scales consume the selected adjacency. The factored second-order operator remains \(D_1A^2D_2\), without materializing \(A^2\). Social graphs are unchanged. Cache identity includes split content, weighting mode, and canonical half-life.

Implementation: `T-CLDS/dataloader.py`, `train.py`, `smoke.py`, and `evaluate_checkpoint.py`; `model.py` is unchanged. The Phase 4A suite passed 10 tests in 13.001 seconds. It covers decay and duplicate aggregation, training-only timestamps, none/infinite-half-life equivalence, cache isolation, propagation/support/social graph invariants, both training stages, manually calculated ranking metrics, early stopping, stage-boundary resume, validation curves, and deferred/selected-checkpoint test evaluation. Existing PyTorch sparse-CSR beta and social-degree divide-by-zero warnings appeared; the latter is followed by the loader's existing zeroing of infinite inverse degrees.

Ranking inspection confirmed candidate-catalog scoring, training-positive masking, and requested-split targets. Validation checkpoint selection uses NDCG@10 (`ndcg[0]` for `ks=(10,20)`). All temporal candidate configs suppress test scoring; the separate selected-checkpoint evaluator is for one test evaluation after selection.

## Training-only decay statistics

Calculated from `ciao_temporal_85_5_10/train.csv` only: 241,513 event rows, 240,156 unique user-item pairs, 7,053 users, and 83,352 items. Age is relative to the maximum timestamp in training. Timestamps from validation and test were not read for this analysis.

| Age percentile | p01 | p05 | p10 | p25 | p50 | p75 | p90 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Days | 39 | 199 | 424 | 987 | 1,961 | 2,910 | 3,113 | 3,218 | 3,292 | 3,338 |

**Event-weight distribution:** percentiles below are over the 241,513 training events. Values are the implemented float32 event weights; quantiles are reported to practical precision.

| Half-life (days) | p0 | p10 | p25 | p50 | p75 | p90 | p95 | p99 | p100 | Mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 30 | 3.20e-34 | 5.80e-32 | 6.31e-30 | 2.10e-20 | 1.25e-10 | 5.56e-5 | 0.0101 | 0.406 | 1 | 0.01084 |
| 180 | 2.62e-6 | 6.22e-6 | 1.36e-5 | 0.000525 | 0.0224 | 0.195 | 0.465 | 0.861 | 1 | 0.06303 |
| 365 | 0.00177 | 0.00271 | 0.00398 | 0.0241 | 0.153 | 0.447 | 0.685 | 0.929 | 1 | 0.13058 |
| 730 | 0.0420 | 0.0520 | 0.0631 | 0.155 | 0.392 | 0.669 | 0.828 | 0.964 | 1 | 0.26191 |
| 1,460 | 0.205 | 0.228 | 0.251 | 0.394 | 0.626 | 0.818 | 0.910 | 0.982 | 1 | 0.45931 |

| Half-life | ESS, events | ESS, coalesced pairs | ESS / event count | Events with weight <1e-6 | Events with weight <1e-3 | Sum of weights |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 4,981 | 4,972 | 2.06% | 85.51% | 93.14% | 2,619.10 |
| 180 | 30,600 | 30,529 | 12.67% | 0% | 55.20% | 15,221.82 |
| 365 | 64,425 | 64,219 | 26.67% | 0% | 0% | 31,537.47 |
| 730 | 126,865 | 126,324 | 52.53% | 0% | 0% | 63,253.53 |
| 1,460 | 194,537 | 193,288 | 80.55% | 0% | 0% | 110,928.61 |

ESS is \((\sum w)^2/\sum w^2\), calculated both over individual events and after summing repeated user-item coordinates. It is a concentration diagnostic, not a count of statistically independent observations. The near-zero cutoffs are explicit numeric diagnostics; 365-day weights are all above 0.001, but their median is still only 0.024.

**Weighted graph degree distributions:** degrees sum coalesced event weights by user or item. Values are in weighted-event units; they are not integer interaction counts.

| Half-life | User mean | User p10 | User p50 | User p90 | User p99 | User max |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 0.371 | 2.47e-29 | 5.23e-15 | 0.0658 | 9.35 | 81.59 |
| 180 | 2.158 | 0.000166 | 0.02399 | 3.804 | 38.45 | 244.27 |
| 365 | 4.471 | 0.0517 | 0.615 | 9.156 | 60.89 | 325.45 |
| 730 | 8.968 | 0.744 | 3.285 | 18.36 | 98.84 | 466.04 |
| 1,460 | 15.728 | 2.549 | 7.543 | 31.53 | 147.02 | 656.18 |

| Half-life | Item mean | Item p10 | Item p50 | Item p90 | Item p99 | Item max |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 0.0314 | 2.25e-30 | 2.82e-12 | 0.0226 | 0.812 | 8.95 |
| 180 | 0.1826 | 1.48e-5 | 0.01347 | 0.597 | 1.875 | 15.96 |
| 365 | 0.3784 | 0.00461 | 0.1349 | 0.905 | 3.299 | 50.01 |
| 730 | 0.7589 | 0.0699 | 0.4308 | 1.458 | 5.979 | 179.30 |
| 1,460 | 1.3308 | 0.2643 | 0.7210 | 2.423 | 10.629 | 397.17 |

## Effect of source-compatible normalization

The implementation computes `d1 = 1/sqrt(degree(A))` and `d2 = 1/sqrt(A @ degree(A))` from the weighted float32 adjacency. First-order propagation is `D1 A D1`; second-order propagation is factored as `D1 A^2 D2`. To quantify the first-order effect, I compared each coalesced edge's normalized coefficient with its coefficient under `none`, including the change in both endpoint `D1` factors. The `D2` results below compare inverse-square-root factors node by node; they are not path-level two-hop coefficient ratios.

| Half-life | Median user/item D1 multiplier vs none | Median user/item D2 multiplier vs none | First-order normalized edge ratio p50 / p90 / p99 | Zero D2 factors (users / items) |
|---:|---:|---:|---:|---:|
| 30 | 5.50e7 / 7.33e5 | 7.17e9 / 1.49e6 | 1.31e-5 / 0.991 / 5.18 | 12 / 10,772 |
| 180 | 27.9 / 10.8 | 219 / 65.8 | 0.444 / 1.50 / 4.13 | 0 / 0 |
| 365 | 5.56 / 3.48 | 22.8 / 9.78 | 0.815 / 1.45 / 3.15 | 0 / 0 |
| 730 | 2.41 / 1.93 | 5.52 / 3.48 | 0.945 / 1.31 / 2.15 | 0 / 0 |
| 1,460 | 1.56 / 1.41 | 2.43 / 1.93 | 0.981 / 1.17 / 1.55 | 0 / 0 |

Normalization partly offsets raw edge downweighting and amplifies some normalized edge coefficients above baseline: the first-order p90 exceeds one at every tested half-life. At 1,460 days the median normalized coefficient is close to baseline even though the median raw event weight is 0.394. At 365 days the median normalized edge coefficient is 0.815. These are graph-operator diagnostics, not ranking-performance results.

The 30-day setting is numerically pathological for the current float32 two-hop degree calculation: `A @ degree(A)` underflows to zero for 10,772 item nodes (12.9% of the item catalog) and 12 users, making their `D2` factors zero. It also leaves 85.5% of event weights below 1e-6 and an event ESS of about 2.1% of the training rows. The 180-day setting avoids zero `D2` values, but 55.2% of its event weights are below 0.001 and its ESS is 12.7%. These findings argue against using 30 or 180 days in the initial candidate set.

## Candidate recommendation and configs

Use **365, 730, and 1,460 days** as strong, moderate, and gentle decay probes, respectively. Their event ESS fractions are 26.7%, 52.5%, and 80.6%; no event weights fall below 0.001; and their minimum weights are approximately 0.00177, 0.0420, and 0.205. The 365-day probe remains strong (median raw weight 0.024), while 730 and 1,460 preserve progressively more historical mass. This is a training-statistics recommendation only; no winner is selected without validation experiments.

Fast configs are `fast_clds_chrono85.json` and `fast_tclds_s1.json`/`s2.json`/`s3.json`, where S1/S2/S3 are now 365/730/1,460 days. All four use dimension 64, 3 layers, batch 4,096, seed 2020, epochs 0–499 (500 updates because the loop is inclusive), stage transition 200, eval interval 10, patience 10, minimum fine-tuning 100, and test evaluation disabled. They differ only in interaction weighting. Full-profile recommended candidates are `clds_chrono85_decay365.json`, `clds_chrono85_decay730.json`, and `clds_chrono85_decay1460.json`; prior 30/180-day diagnostic configs remain available but are not the recommended initial set. The baseline `clds_chrono85.json`, prior results, and `CLDS-original/` remain unchanged.

## Approved local GPU smoke benchmark

Ran on the full Phase 3 training dataset using the GTX 1660 Ti (6 GiB), Python 3.10.11, Torch 2.6.0+cu126, CUDA 12.6, dimension 64, 3 layers, seed 2020, stage boundary 200, and temporal mode `none`. Each smoke performed exactly two optimizer updates per stage, checked finite losses/gradients, evaluated validation only, and deferred test. All three completed without OOM. Validation metrics after these few updates were zero and are not model-performance results.

| Batch | Steps/epoch | Stage-one estimate | Stage-two estimate | Warm update propagation, stage 1 / 2 | Validation time | Peak allocated | Max 500-update schedule estimate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 118 | 56.04 s | 80.04 s | 54.5 / 60.0 ms | 6.34 s | 485 MiB | 9.84 h |
| 4,096 | 59 | 17.76 s | 25.83 s | 32.0 / 33.8 ms | 3.48 s | 485 MiB | 3.17 h |
| 8,192 | 30 | 12.15 s | 18.27 s | 34.2 / 34.9 ms | 3.82 s | 485 MiB | 2.23 h |

Epoch estimates use training sampling plus the second measured update per stage; propagation is the interaction-graph forward component of that warm update. Peak reserved CUDA memory was 584/590/580 MiB for batch sizes 2,048/4,096/8,192. The first run built the graph cache (12.57 s) and measured negative sampling at 11.73 s; subsequent runs reused the cache (0.18/0.15 s graph load) and measured sampling at 5.47/5.79 s. The one-run-per-size sampling variation makes the schedule estimates noisy, particularly the 2,048 estimate. They are GTX 1660 Ti smoke extrapolations without early stopping, not Kaggle T4 runtime measurements.

The results show batch 8,192 fits this GPU with substantial headroom, but batch 4,096 already reduces the 64-dimension estimate to 3.17 h and is a more conservative initial Kaggle setting. Keep dimension 64 for the fast profile; the benchmark gives no memory reason to reduce it. Run the Kaggle T4 smoke benchmark before committing to the 500-update schedule because accelerator throughput and actual evaluation costs differ.

## Kaggle protocol and limits

In the notebook setup cell, set `CONFIG_NAME` to one of the four fast configs. For a custom experiment, use the profile, mode, half-life, and stage-boundary controls in the experiment-control cell. Keep test scoring disabled for all candidate runs. First run FAST-CLDS, then the three temporal candidates; compare validation curves and NDCG@10 only within this profile. Optionally extend to 1,000 updates only if validation is still improving and the accelerator budget allows it. After selecting a half-life, run the separate test evaluator once on its `best_validation.pt` checkpoint.

The prior user-provided full-profile Kaggle baseline remains measured at 23,854 seconds (about 6.63 hours), early stopping at epoch 2,430 and selected epoch 2,130. This is separate from the fast profile. Phase 4B is not started.

## Kaggle fast-profile validation in progress — 2026-12-18

Inspected the user-provided result archives `F:/Users/ParadoX/Downloads/fast_clds_chrono85.zip` and `F:/Users/ParadoX/Downloads/fast_tclds_s1.zip` as ZIP data only; archive contents were not executed. Both report the same split ID (`0579c7e2eefb68cc`) and Tesla T4 environment (Python 3.13.16, Torch 2.11.0+cu130, CUDA 13.0). Their configs match on the fast-profile settings: batch 4,096, dimension 64, 3 layers, seed 2020, transition at 200, and test evaluation deferred. The changed parameter is interaction weighting: FAST-CLDS uses `none`; S1 uses `single_decay` with a 365-day half-life.

| Run | Best validation epoch | Best validation NDCG@10 | Session training time | Peak allocated CUDA memory | Test |
|---|---:|---:|---:|---:|---|
| FAST-CLDS | 420 | 0.0117053093 | 4,662.53 s (77.71 min) | 515,940,864 bytes | Deferred |
| S1, 365 days | 260 | 0.0106154309 | 2,936.80 s (48.95 min) | 515,940,864 bytes | Deferred |

S1 is 0.0010898785 NDCG@10 below FAST-CLDS on this validation run (about 9.31% lower relative to the control). The baseline validation curve reaches configured epoch 499; S1's curve ends at epoch 360. These are one-run validation observations without uncertainty estimates. They do not select a half-life, because the 730- and 1,460-day candidate runs are still in progress according to the user.

The FAST-CLDS archive's Kaggle T4 batch benchmark estimates the maximum fast schedule at 1.764/1.310/1.089 hours for batches 2,048/4,096/8,192, with about 486 MiB peak allocated at each size. These remain smoke-based estimates rather than measured full-run durations.

### Completed fast-profile validation comparison — 2026-12-18

Inspected the user-provided archives `F:/Users/ParadoX/Downloads/fast_tclds_s2.zip` and `fast_tclds_s3.zip` as ZIP data only. No archive contents were executed. S2 and S3 match the earlier runs on split ID `0579c7e2eefb68cc`, Tesla T4, Python 3.13.16, Torch 2.11.0+cu130, CUDA 13.0, batch 4,096, dimension 64, 3 layers, seed 2020, transition at 200, and test-deferred setting. The verified config difference is the half-life.

| Run | Half-life | Best validation epoch | Best validation NDCG@10 | Session time | Curve last epoch | Test |
|---|---:|---:|---:|---:|---:|---|
| FAST-CLDS | none | 420 | 0.0117053093 | 4,662.53 s | 499 | Deferred |
| S1 | 365 days | 260 | 0.0106154309 | 2,936.80 s | 360 | Deferred |
| S2 | 730 days | 210 | 0.0100813244 | 2,526.42 s | 310 | Deferred |
| S3 | 1,460 days | 210 | 0.0087425463 | 2,488.52 s | 310 | Deferred |

All four runs report peak allocated CUDA memory of 515,940,864 bytes. Among the three temporal candidates, 365 days has the highest validation NDCG@10. For this single-seed fast-profile comparison, S2 is 5.03% below S1 and S3 is 17.64% below S1; S1, S2, and S3 are respectively 9.31%, 13.87%, and 25.31% below FAST-CLDS. Therefore 365 days is the validation-preferred half-life within the fast candidate set. This comparison has no uncertainty estimate, is limited to this fast profile, and does not establish a general temporal-method improvement; it is not directly comparable to the full-profile baseline.

All four results retain `test: null` and `test_evaluation: deferred`. The next protocol step is one separate test evaluation using the S1 `best_validation.pt` checkpoint, if proceeding with the stated validation-selection rule. Do not test-score the other candidates. Phase 4B is not started.
