# Operations, deadlines and recovery

Use the upload package, not the superseded source preview. **The queue itself has no internal deadline check.** Use the external admission check and timer below, and supervise transitions. Do not leave an allocation unattended without a tested site scheduler, a verified off-host backup process and sufficient time for the entire manifest. There is no automatic cloud sync. An SSH session, tmux or pending extension is not a storage guarantee.

## Access and setup

Obtain VPN software/profile, MFA instructions, host, port, user, public host fingerprint, scheduler/job wall time, official expiration including UTC offset, disk quota and persistence, charging start and rounding. Verify both supervisor approval and the price/free-period policy. No secrets in command history. If allowed, create a passphrase-protected key locally with `ssh-keygen -t ed25519 -f "$HOME\.ssh\university_phase9b"` only for a new filename; give admins only the .pub file. Pass `-i "$HOME\.ssh\university_phase9b"` to SSH and SCP. Reconnect VPN first. A built-in Windows profile is not interchangeable with a proprietary client.

Follow START_HERE.md. For Slurm or PBS use site-provided job commands; stay inside one GPU allocation. Check `date -u`, `nvidia-smi`, `lscpu`, `taskset -pc $$`, `cat /proc/self/cgroup`, `free -h`, `df -h .`, `quota -s` if supported. Check the actual cgroup CPU quota/cpuset and memory cap, including parent groups. Host CPU/RAM may exceed the allocation. If needed set `export CPU_LIMIT=4` using the assigned lower limit. Do not override scheduler GPU mapping. Check the assigned UUID, free VRAM and competing processes. Confirm space for wheels, caches, multiple copies of checkpoints per run and exports. Use private persistent storage on one filesystem with atomic rename and hard links. Avoid network filesystems with unreliable flock. The user lock does not stop jobs owned by others.

Python 3.10–3.12 x86-64: prefer a university module with venv. If setup failed after creating the venv, diagnose rather than deleting it. Activate `source ../venv/bin/activate` and use `python -m pip install --only-binary=:all: -r requirements.txt` or a trusted approved wheelhouse with `--no-index --find-links PATH`. Run `python -m pip check`, `python -m pip freeze`, `sha256sum -c SHA256SUMS`, `python -B common.py --gpu`. Retain the package freeze. No driver replacement or system CUDA toolkit by default. Driver/CSR errors, wrong GPU, unsupported wheels or low disk: stop and consult admins. Pin differences require a separate compatibility check. Kaggle T4 used a different Python/Torch/CUDA stack; compare outcomes with that provenance, do not transplant its optimizer.

## Performance and planning

Read BENCH.md. Cold CSV parsing, CSR construction and MR weighting cost CPU/RAM. SP is static here; no ordinal temporal trust computation. No cross-seed graph-cache sharing: a split/config hash alone cannot detect an incomplete social cache. Production sampling, RNG order, shuffle, one transfer per sampled column, full-catalog scoring and stable sort are unchanged. Extra workers, pinned transfer, concurrent sampling and prefetch would need evidence of speedup and identical samples before adoption. Sparse GPU propagation, scalar synchronization, CPU candidate masks/sorting (especially Epinions) and checkpoint copying are distinct bottlenecks. Auto caps at eight, inter-op one. If repeats disagree, keep the production arithmetic and conservative auto setting or one thread within quota; do not infer CPU speed from utilization. Record per repeat: threads, wall seconds, both stages, validation, sampling, CPU, GPU idle proxy, RAM, losses and equivalence. FP32 reduction order and sparse CUDA kernels can differ across stacks. No guarantee of bitwise CUDA replay.

From `~/phase9b/source` in the activated venv, after explicit probe approval:

```bash
python -u bench.py --approve-benchmark --fast --threads "$N" --output ../fast01
python project.py ../full01 --fast ../fast01 --plan ciao_primary3 ciao_ablations1 epinions_fast --setup 1 --benchmark 1 --backup 1 --heldout 1 --buffer 2 --margin 0.15 --rate 19000
```

The four 1-hour numbers are examples, not estimates. Replace with measured or approved reserves. All times in hours except report `*_s`/`*seconds*`. Groups: ciao_primary3/5, ciao_ablations1/3, epinions_primary3/5, epinions_fast and optional epinions_ablations1/3. Choose disjoint names. Full reports project 2500/3000/4000/5000 hypothetical horizon scenarios (final check included), and 10000 maximum passes. These are not stopping-rule changes or predicted early stops. Fast uses 500 only with fast probes. Every save is priced like a best+last write, ablations use W as an unverified proxy. Add extra reserve for monitoring, growth of logs, startup, download throughput and run variability. Compare against actual cadence before trusting forecasts. `reservation_toman` prices the entire allocation; `elapsed_toman` assumes usage billing. Free 48 applied at most once to a combined plan. Setup, interruptions and idle time may be charged. Confirm the provider's clock. Record three vs five matched seeds in writing before new outcomes. Prioritize Ciao matched primary then seed-2020 ablations; prioritize Epinions matched replication over extra ablation seeds if transfer is the main question. If a scope does not fit, seek another allocation rather than shortening it. No seed selection by outcome. Keep historical TBPR negative result; do not rerun.

## External deadline controls (Linux, live verification mandatory)

Use the earlier of job end and VPN expiry, with ISO UTC offset. Check clock skew. Set `EXPIRY`, `N`, `TOKEN` (manually reviewed NAME:SHA256 from --check), `BACKUP_H` (extra download time beyond buffer), `LEAD_S` (conservative grace for more than one 10-epoch interval plus validation and ZIP creation) and `NAME` in the shell. A two-hour safety buffer is the minimum recommended here. Validate GNU timeout, STOP behavior and checkpoint interval in a separately authorized pilot before overnight work. A site scheduler must not kill the process sooner. Example after training approval only:

```bash
set -euo pipefail
umask 077
NAME=ciao_primary3
python queue_runs.py --manifest "$NAME" --check
: "${EXPIRY:?}" "${TOKEN:?}" "${N:?}" "${LEAD_S:?}" "${BACKUP_H:?}"
test ! -e STOP
sha256sum --quiet -c SHA256SUMS
python project.py ../full01 --plan "$NAME" --hours 120 --buffer 2 --expires "$EXPIRY" --backup "$BACKUP_H" | tee ../admission-$(date +%s).json
SECONDS_LEFT=$(python -c 'import project,sys; print(int(project.deadline(sys.argv[1],120,2)-float(sys.argv[2])-3600*float(sys.argv[3])))' "$EXPIRY" "$LEAD_S" "$BACKUP_H")
test "$SECONDS_LEFT" -gt 0
time timeout --signal=INT "${SECONDS_LEFT}s" python -u queue_runs.py --manifest "$NAME" --threads "$N" --approve "$TOKEN" 2>&1 | tee ../train-$(date +%s).log
```

The check rejects a whole plan that does not fit at projected maximum plus margin. It conservatively counts even completed jobs. Add `--fast ../fast01` for fast estimates. Replace 120 and 2 consistently for other approved lengths/buffers. Do not count already elapsed costs against remaining wall time twice. GNU timeout sends INT to request the existing safe checkpoint pause; code 124 needs inspection, not automatic retry. There is no forced kill. A hung process or delay larger than LEAD_S can miss the deadline. The queue will not recalculate before each transition; monitor drift and `touch STOP` in advance. Direct queue invocations bypass external controls. See QUEUE.md for transfer options and optional seed gate. Never approve a token by scripting its calculation.

## Monitor and preserve

Detach Ctrl+B then D. Reconnect `tmux attach -t phase9b`. On a second authorized terminal in the same source folder:

```bash
source ../venv/bin/activate
tail -F queue.jsonl
# In separate terminals:
nvidia-smi -i GPU-UUID -l 5
ps -u "$USER" -o pid,etime,pcpu,rss,args
python monitor.py GPU-UUID PID > ../monitor-$(date +%s).jsonl
python -c 'import project,sys; print(project.deadline(sys.argv[1],120,2)/3600,"hours until buffer")' "$EXPIRY"
df -h .
```

Use the actual UUID and PID. Logs include local paths; keep them private. `queue.jsonl` has events, while the console log contains details. Check `runs/ID/done.json`, read-only --check while idle and session timings. `touch STOP` while active and wait for a saved event. Record remaining time hourly and before each transition. Do not assume persistence after termination.

For **incremental active backups**, pin the published immutable ZIP with a hard link on the same filesystem under a new unique name. No live model files or temporary directories. If rotation races the link, start again with the current pointer. Use one snapshot per chosen interval, e.g. hourly, adjusting for throughput. Keep remote snapshots private and budget disk for retained links. Use a fresh `ID` value for each experiment:

```bash
set -eu
umask 077
: "${ID:?}"
H=$(python -c 'import queue_runs as q,sys; print(q.latest(sys.argv[1])[1])' "$ID")
ln "checkpoints/$ID/$H.zip" "../$ID-$H.zip"
sha256sum "../$ID-$H.zip"
```

Require the digest to equal H. Download and recheck off-host immediately. For each completed ID copy the immutable `runs/ID` tree with `scp -r` into a fresh local directory and verify each `done.json` member. Keep setup, freeze, allocation metadata, logs, benchmark and session reports. During the buffer stop first, re-check and export while idle:

```bash
python queue_runs.py --manifest "$NAME" --check
python queue_runs.py --manifest "$NAME" --export ../final01.zip
sha256sum ../final01.zip
```

The consolidated archive excludes raw data, environment logs, heldout results and benchmark files. Transfer those reports separately if applicable; keep the exact local source and data. For Windows use a new empty local directory, save the expected digest through the trusted SSH session:

```powershell
scp -P $port "${server}:phase9b/final01.zip" .
if ($LASTEXITCODE) { throw 'Download failed' }
Get-FileHash .\final01.zip -Algorithm SHA256
sftp -P $port $server
```

Use `reget phase9b/final01.zip final01.zip` inside SFTP to resume only the same immutable object. Compare the entire digest. Repeat for ID-H.zip. Confirm backups before releasing compute; SSH disconnect alone may not stop billing. On a new allocation verify identical deployment files/runtime, restore completed run folders only to absent destinations, then verify --check. For a partial run transfer the trusted inner ID-H.zip, not the outer archive. Follow QUEUE.md `--resume` and `--sha256` with the deadline guard. Archive STOP under a unique name only when deliberately restarting. Never load arbitrary pickled data. If a pointer, bundle or run is damaged, preserve it and recover into a fresh workspace from the latest verified local backup. Work since that checkpoint may be lost. Assume no storage or download grace after expiry.

FAST and FULL remain separate; results use one validation-selected checkpoint per seed. See ANALYSIS.md. Freeze all comparisons before separately authorizing held-out evaluation. Chronological interactions do not make static trust leakage-free; future social relationships may be present. No significance inference from checkpoint counts or positive means.
