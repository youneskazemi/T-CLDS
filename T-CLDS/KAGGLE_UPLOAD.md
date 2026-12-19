# Upload and run the CLDS baseline on Kaggle

## Files to upload

The final Phase 4A code bundle is prepared separately under `F:\Thesis\kaggle_upload_phase4a_final_20261218\`:

- `tclds_phase4a_code_release3.zip` contains the temporal-weighting implementation, full and fast configs, test-only evaluator, smoke benchmark controls, and final Kaggle notebook. Use this archive; other similarly named zips in the folder are earlier drafts.
- Reuse the existing `ciao_temporal_85_5_10.zip` data bundle from `F:\Thesis\kaggle_upload_ready_mcp_20261217\`; the Phase 4A changes do not alter the dataset.

Each archive has its files at the archive root. Keep the Phase 4A code dataset separate from the 2026-12-17 baseline code dataset so the frozen package and baseline results remain preserved.

## Upload through Kaggle

1. Sign in at Kaggle. Create a new private code dataset named `t-clds-phase4a` and upload `tclds_phase4a_code_release3.zip`. This must be a separate dataset from the preserved baseline code dataset.
2. Attach the existing private `ciao-temporal-85-5-10` dataset; no new Ciao data archive is needed.
3. Create a Kaggle Notebook from `T-CLDS/notebooks/phase3_baseline_kaggle.ipynb`, attach the Phase 4A code and data datasets, and enable a GPU accelerator.
4. In the setup cell, set `TCLDS_CODE_DIR` and `CIAO_DATA_DIR` to Kaggle's input mount directories, for example `/kaggle/input/t-clds-phase4a` and `/kaggle/input/ciao-temporal-85-5-10`. Each directory should contain its corresponding zip file.
5. Run setup and the normal smoke cell. Check the GPU, finite losses and gradients, validation evaluation, and peak memory before training. Temporal configs suppress test evaluation.

## Select a profile and run

In the notebook setup cell, set `CONFIG_NAME` to the desired config; the experiment-control cell writes a resolved per-run config. For a custom run, use its `PROFILE_OVERRIDE`, `MODE_OVERRIDE`, `HALF_LIFE_OVERRIDE`, and `STAGE_OVERRIDE` settings. The batch-size benchmark is opt-in through `RUN_BATCH_BENCHMARK`. For the four fast experiments, choose these configs one at a time:

- `fast_clds_chrono85.json` — FAST-CLDS control.
- `fast_tclds_s1.json` — 365-day half-life (strong decay).
- `fast_tclds_s2.json` — 730-day half-life (moderate decay).
- `fast_tclds_s3.json` — 1,460-day half-life (gentle decay).

Run FAST-CLDS before interpreting temporal validation scores. Each fast run uses seed 2020, dimension 64, 3 layers, batch 4,096, 500 updates, a stage transition at 200, validation every 10 stage-two epochs, patience 10, and at least 100 fine-tuning epochs. The four configs differ only in interaction weighting; temporal candidates disable test scoring. Compare validation NDCG@10 and curves only within this profile; do not compare fast results directly with the full-profile baseline.

A local GTX 1660 Ti benchmark at dimension 64 completed all three sizes without OOM: the maximum 500-update schedule estimates were 9.84/3.17/2.23 hours at batches 2,048/4,096/8,192, with about 485 MiB peak allocated. These are short-smoke extrapolations, not measured full-training times; sampling varied across the three runs. Keep batch 4,096 for the initial fast profile. Before launching the schedules, set `RUN_BATCH_BENCHMARK = True` in the notebook experiment-control cell to measure the Kaggle GPU. The cell saves per-size JSON reports plus `summary.json` under `artifacts/batch_benchmarks/`. The benchmark and candidate configs defer test scoring.

The full profile uses `clds_chrono85.json` and preserves the baseline schedule. Recommended full-profile temporal candidates use `clds_chrono85_decay365.json`, `clds_chrono85_decay730.json`, and `clds_chrono85_decay1460.json`; the older 30/180-day configs remain diagnostic only. Select a half-life by validation NDCG@10 only. After selection, set `TCLDS_TEST_CHECKPOINT` to that run's `best_validation.pt` and run the separate test-evaluation cell once.

The training cell runs the selected schedule. To checkpoint and pause before final test evaluation, set `TCLDS_STOP_AFTER_EPOCH` in the setup cell to an epoch within the configured horizon. Run the training cell, then the save-bundle cell. Download `tclds_artifacts.zip` from notebook outputs and upload it as a new private Kaggle Dataset. It contains checkpoints, logs, validation curves, resolved config, smoke reports, and reusable graph caches.

For a later session, attach that artifact dataset and set `TCLDS_ARTIFACTS_INPUT` to its Kaggle input directory. The notebook copies prior logs and caches into writable storage and auto-selects a checkpoint only when one run is present. For multiple runs, set `TCLDS_RESUME` and, when available, `TCLDS_BEST_CHECKPOINT` to the matching checkpoint paths. Keep the run config, data split, Kaggle runtime, and GPU count identical across resume sessions.

## Upload and execution limits

The connected Kaggle tool list includes dataset-file upload and a notebook save-and-run action. This session's Kaggle calls still return `Unauthenticated`; run `/mcp auth kaggle` in the interactive Claude Code prompt before using them. There is no explicit dataset-create action in the current tool list, so create the two private datasets in Kaggle first. Do not paste an API token into chat. The notebook has not yet been run on Kaggle.