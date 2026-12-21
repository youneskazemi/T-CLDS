# Phase 9B benchmark

Run `python -B test_bench.py` for synthetic checks. This reads the release manifests and uses a fake clock and optimizer. It needs no GPU or datasets.

## After benchmark approval

Complete `START_HERE.md` preflight first. Use a single allocated GPU, keep the scheduler's device mapping, and choose a new output directory on the same filesystem as future checkpoints. Run only the approved command from `source/`.

```sh
python -B bench.py --approve-benchmark --output ../bench-sweep --sweep
python -B bench.py --approve-benchmark --output ../bench-full --threads auto
python -B bench.py --approve-benchmark --output ../bench-fast --fast --threads auto
```

The default command measures CLDS-E and W on Ciao and Epinions with the full seed 2020 configs. `--fast` selects both Epinions fast configs for seed 2021. Each worker takes the shared GPU lock and checks the split, config and GPU. Workers run sequentially in fresh processes. A failed worker stops the batch. Keep partial reports for diagnosis and use a new directory for retries.

## Choosing CPU threads

`auto` uses up to eight allocated threads. For a fixed count, replace `auto` with a positive integer within the detected allocation. The sweep runs Ciao W twice per setting, including auto, 1, 4, 8, 16, 32 and the allocation limit capped at 32 where available. Require identical validation metric dictionaries as well as close FP32 losses (small reduction-order tolerance, not proof of identical rankings). Among passing trials compare the slower repeat’s projected_pair_s, a proxy for two Ciao epochs including sampling, 118 mean updates per stage and 1/10 of each validation. Keep auto if the apparent speed gain is within repeat noise. Check the choice on both datasets via measured full epochs. Each trial has its own subdirectory. Both stages include full validation. The sweep skips full training epochs and checkpoint writes.

Read `sweep.json` for median seconds per update, validation times and the percentage change on repeat. Each trial compares all 14 losses against the first auto trial with relative tolerance 1e-5 and absolute tolerance 1e-7. A mismatch causes a nonzero exit. Check auto repeatability and investigate drift before changing threads. Keep auto if the timings overlap or the two stages disagree. The sweep never changes training settings.

## Reading a report

Each `<run_id>.json` records the GPU UUID, software stack, allocation, thread count, split, config and CUDA peak allocated and reserved bytes. The matching JSONL file samples GPU utilization, memory, temperature, power, CPU load, RAM and disk about every two seconds. Idle percentages are 100 minus mean sampled host CPU or GPU utilization across the worker, including setup and validation. Missing GPU utilization yields null. Brief peaks can fall between samples.

`init_s` covers dataset, graph, model and optimizer setup with a fresh temporary cache. Each stage uses two warm-up updates and five timed updates with CUDA synchronization. `sampling_s` covers the separate probe sampler and device transfer. The full `epoch_s` already includes its own sampling, optimizer steps and diagnostics. `updates` counts completed optimizer steps in that epoch alone. Validation has its own `validation_s`.

`checkpoint_s` times both best and last atomic saves after stage two, plus a temporary uncompressed session ZIP of both files and its SHA-256 pass. It omits production logs, pointer updates and cleanup. Temporary data is removed when the worker exits normally.

Stage two jumps to its configured start epoch on the same model. Losses and validation metrics are diagnostic only. The benchmark never evaluates the test split or produces a resumable training run.
