# Experiments

## E01: Training-only half-life and normalization diagnostics
- **Verifies**: candidate weight severity and the behavior of source-compatible degree normalization.
- **Setup**: Phase 3 `train.csv`, 241,513 events, 240,156 unique user-item pairs; half-lives 30, 180, 365, 730, and 1,460 days; loader-equivalent float32 graph values.
- **Procedure**: calculate event-weight percentiles, event and coalesced-pair ESS, near-zero proportions, weighted user/item degrees, inverse-square-root degree-factor ratios, and first-order normalized edge coefficient ratios. Use training timestamps only.
- **Metrics**: weight quantiles; ESS; proportions below 1e-6 and 1e-3; degree percentiles; zero D2 factors; normalized edge coefficient ratios.
- **Result**: 30 days yields 85.51% of event weights below 1e-6 and zero D2 factors for 10,772 items and 12 users; 180 days yields 55.20% below 1e-3; 365/730/1,460-day event ESS is 26.67%/52.53%/80.55% of rows. Recommend these latter three as strong/moderate/gentle validation probes; no winner selected.
- **Evidence**: `../../research-notes/phase4a_temporal_weighting.md`.

## E02: Short local batch-size smoke
- **Verifies**: finite training behavior and planning-time/memory estimates at batch sizes 2,048, 4,096, and 8,192 for a 64-dimensional fast profile.
- **Setup**: GTX 1660 Ti 6 GiB; Python 3.10.11; Torch 2.6.0+cu126; CUDA 12.6; full Phase 3 training dataset; 3 layers; seed 2020; stage boundary 200; no temporal weighting; validation only.
- **Procedure**: two optimizer updates per training stage per batch size; stop on OOM (none occurred); estimate maximum 500-update schedule from sampling and the second measured update per stage.
- **Metrics**: stage epoch estimates, warm interaction propagation per update, validation time, peak allocated/reserved memory, maximum-schedule extrapolation.
- **Result**: all three sizes completed. Peak allocated memory was about 485 MiB each. Maximum-schedule estimates were 9.84/3.17/2.23 hours for 2,048/4,096/8,192. Sampling measurements varied, so estimates are noisy and not full-run timings. Dimension 64 and batch 4,096 are recommended for the initial fast Kaggle profile, pending a Kaggle T4 timing check.
- **Evidence**: `evidence/tables/smoke_b2048.json`, `smoke_b4096.json`, `smoke_b8192.json`.

## E03: Fast-profile temporal ranking comparison
- **Status**: planned, not run.
- **Setup**: FAST-CLDS control and 365/730/1,460-day temporal variants, same seed, dimension, layers, batch, optimizer, split, epoch schedule, and validation cadence; only interaction weighting differs.
- **Procedure**: train FAST-CLDS first, then candidates; select checkpoints by validation NDCG@10; compare validation curves only; do not evaluate test while tuning.
- **Decision rule**: recommend a half-life based on validation NDCG@10 and curve stability. Evaluate test once only after the half-life is selected.
