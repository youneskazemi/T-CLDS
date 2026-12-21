# Single-GPU queue

From the release directory, choose a file in `manifests/`. Replace `NAME` with its stem, without `.json`. Check the IDs and order before approving anything.

```sh
python -B queue_runs.py --manifest NAME --check
```

This inspects the data, profiles, available CPU resources and existing run files without starting training, acquiring the training lock or loading checkpoint pickles. A local recovery digest confirms file integrity only. The trainer checks the actual graph, runtime and checkpoint state on restore. Do not rely on a check made while another process is writing.

**Only after approval**, copy the entire `NAME:SHA256` value from the check. Expose one GPU. Do not compute a fresh token automatically at launch. A changed manifest needs another review.

```sh
python -u queue_runs.py --manifest NAME --approve NAME:SHA256
```

Add `--approve-extra-seeds` for a manifest containing optional seeds 2023 or 2024. Benchmark manifests are excluded. Use `--threads N` to request a CPU thread count. The queue holds one lock, processes the list in order and stops on the first failure. `queue.jsonl` records starts, resumes, skips, pauses, failures and completions. Redirect stdout and stderr to your job log to keep console diagnostics. No queue command scores the test split.

## Pause and continue

- Add `--stop-after-epoch N` to pause the first unfinished run at an absolute, zero-based epoch before its final epoch. If patience stops it earlier, the queue publishes that result and exits.
- To stop a running queue, create `STOP` in the release directory. Ctrl+C or SIGTERM during training also requests this. Allow time for the next scheduled checkpoint or completion. Remove `STOP` deliberately before continuing.
- Repeat the approved command without the pause option. Completed runs must pass their hashes, configuration checks and validation replay before the queue skips them. An unfinished run resumes from `checkpoints/ID/latest.json`. If the pointer or files are damaged, stop and inspect them. Do not delete the folder to bypass verification.
- To move a paused run, copy the ZIP named by the pointer and record its SHA256 separately on the trusted source host. On the destination, use the same release and runtime, with the transferred run first among unfinished IDs and no local checkpoint for it. Add `--resume /path/to/session.zip --sha256 TRUSTED_SHA256` to the approved command. Never load a third-party checkpoint: the trainer uses pickle. A hash supplied alongside an untrusted file cannot authenticate it.

The queue writes a new session ZIP before atomically replacing the pointer. The ZIP keeps the full model, optimizer, RNG states, patience counters, config, epoch log, resource records and best validation model when available. A crash can lose work since the last published checkpoint. If the final result was still being written, restart from the previous checkpoint. The final directory appears under `runs/ID/` only after the trainer returns and all files have hashes in `done.json`. Session time starts before trainer setup; an interrupted session counts through its last saved measurement. Peak CUDA allocation resets per session. Sum elapsed seconds and take the largest peak, not their sum.

## Export

```sh
python queue_runs.py --manifest NAME --export /existing/private/directory/results.zip
```

Use a new filename on a filesystem that supports hard links. The export includes verified run files and current recovery bundles for unfinished runs, not datasets or caches. Keep the printed digest separately. This outer archive is for backup, not `--resume`. Keep it private: it contains model weights, paths and hardware details.

`python -B test_queue.py` exercises synthetic CPU training and session transfer without using release datasets or test scores.
