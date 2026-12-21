# Validation reports

Run `python analyze.py MANIFEST > validation.json` from the source directory. Use a filename from `manifests/` without `.json`. Supply multiple non-overlapping manifest names to include ablations with their proposed-model runs. Every listed run must be complete. For example, `python analyze.py ciao_primary5 ciao_ablations3` compares the primary pair on five seeds and each ablation on three. Use each comparison’s `paired_seeds` when reporting results. A single-seed ablation is diagnostic. Freeze the seed count before seeing outcomes. Check the exit status before using redirected output.

The script verifies the completion hashes, replays the epoch log and checks the validation curve. It takes all six metrics from the first stage-two epoch with maximum validation NDCG@10. The results keep dataset, split and training profile separate. For each reference model, positive paired differences favor T-CLDS. Relative improvement is 100 times the difference of the means divided by the reference mean. A zero denominator or a sample SD with only one seed gives `null`. Wins and ties describe these seeds only. Do not infer statistical significance.

Each local run lists session times and peak allocated CUDA bytes. Elapsed time sums recorded sessions; peak memory is the maximum across them. Epoch time excludes validation and checkpoint writes. Do not combine resource measurements across different hardware.

## Add the existing Epinions fast pair

On the original workstation, use the Phase 8 verifier from the thesis repository root. Supply the original seed-2020 archives as data, without extracting or loading checkpoints.

```sh
python -I T-CLDS/scripts/aggregate_epinions.py BASE.zip PROPOSED.zip > seed2020.json
```

Transfer the trusted JSON export to the release host. Run `python analyze.py MANIFEST --seed2020 seed2020.json > validation.json` for the Epinions fast queue. The report retains the T4 metadata and export digest. The export only records peak memory and training time for the last session, so those values cannot establish whole-run cost. The importer trusts the workstation's verification and cannot authenticate an edited export.

## Held-out evaluation

Leave `heldout.py` out of every queue. Freeze the experiment choices and obtain separate approval for the exact run before using `python heldout.py RUN_ID --authorize-test RUN_ID`. The repeated ID is a deliberate confirmation, not access control. Without a match, the script exits before loading the dataset or model.

The script checks `best_validation.pt` against the saved configuration, split and selected validation record. It uses the original evaluator with training items as candidates and masks train positives only. It writes `heldout/RUN_ID/attempt.json` before scoring and `results.json` on success. An existing attempt blocks a second evaluation, including after an interruption. Preserve the directory and investigate any failure before seeking fresh approval. Training results stay unchanged.

Once separately authorized results exist for every primary run, use `python heldout.py --aggregate ciao_primary3 > heldout-summary.json` with the frozen primary manifest. This read-only command verifies the training artifacts, attempt and result identities, evaluator digest, masking policy and population. It never scores a model. Keep the original result digests separately. Hashes computed during aggregation alone cannot authenticate edited scores.

## Reading both reports

Use the matching release and extracted metadata. The validation replay checks pretraining at interval boundaries and the last pretraining epoch. Stage two restarts the interval and includes the configured final epoch if reached. Only stage two enters checkpoint selection.

Coverage counts raw events, warm events with both endpoints in training, excluded cold events and warm repeats. `warm_fraction` and `eligible_fraction` both use raw events as the denominator. The latter excludes repeats too. Users and candidates must match the verified split metadata.

`difference.ci95` gives a two-sided 95% Student t interval for the mean paired difference across seeds, assuming independent, approximately normal differences. It is `null` for one seed. Few seeds make this interval sensitive to individual runs. The reports preserve each seed and never pool users across runs.

Run `python -B test_analysis.py` for synthetic validation, held-out aggregation and authorization checks. These checks do not score a test split.
