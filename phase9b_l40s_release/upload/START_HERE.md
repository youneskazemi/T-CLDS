# University L40S — first benchmark

Use the upload folder only. This runbook supersedes the earlier preview. No allocation, cost or experiment is authorized by the presence of these files. Read OPERATIONS.md before any training. Do not start the clock until VPN, university host key fingerprint, account, job procedure, absolute end time, billing and backup destination are confirmed.

## Windows (only after access and benchmark approval)

Connect through the university-provided client using its profile and MFA. Only if the university supplies a Windows built-in VPN profile, `rasdial "UNIVERSITY_PROFILE"` uses its saved authentication. Never put passwords in a command. Replace host, user and port. Compare the SSH host key to the university's fingerprint. Use a new private remote folder; never reuse an old result tree.

```powershell
Set-Location F:\Thesis\phase9b_l40s_release\upload
$server = 'USER@HOST'
$port = 22
Get-Content SHA256SUMS | ForEach-Object {
  $h,$name = $_ -split '  ',2
  if ((Get-FileHash -LiteralPath $name -Algorithm SHA256 -ErrorAction Stop).Hash -ne $h) { throw $name }
}
ssh -p $port $server 'umask 077; mkdir phase9b'
if ($LASTEXITCODE) { throw 'Check host and fresh path' }
scp -P $port SHA256SUMS source.zip ciao_temporal_85_5_10.zip epinions_temporal_85_5_10.zip "${server}:phase9b/"
if ($LASTEXITCODE) { throw 'Incomplete upload' }
ssh -p $port $server
```

## Linux

Use a university-approved compute shell. With a scheduler obtain the assigned GPU job first; never run on a login node. For direct SSH run `tmux new -s phase9b` first. Compare `sha256sum SHA256SUMS` with Windows `Get-FileHash SHA256SUMS` before extraction.

```bash
set -euo pipefail
umask 077
cd ~/phase9b
sha256sum -c SHA256SUMS
export PYTHON=python3.10
for dir in source ciao_temporal_85_5_10 epinions_temporal_85_5_10; do
  mkdir "$dir"
  "$PYTHON" -m zipfile -e "$dir.zip" "$dir"
done
cd source
bash setup.sh 2>&1 | tee ../setup.log
source ../venv/bin/activate
python -B queue_runs.py --manifest ciao_primary3 --check
```

Stop if anything differs. Confirm one allocated device, GPU UUID, VRAM, CPU quota, disk quota, UTC clock and time remaining. Request authorization for bounded benchmarking if not already granted. No queue command below starts training experiments.

```bash
python -u bench.py --approve-benchmark --output ../sweep01 --sweep 2>&1 | tee ../sweep01.log
```

Review BENCH.md and numerical checks. Choose an allowed thread count based on repeated stable timing; replace the placeholder before proceeding. The full benchmark does real disposable optimization and validation, never test scoring.

```bash
N=REVIEWED_THREAD_COUNT
python -u bench.py --approve-benchmark --threads "$N" --output ../full01 2>&1 | tee ../full01.log
python project.py ../full01 --plan ciao_primary3
```

Stop for review. Do not interpret benchmark validation as scientific evidence or start any manifest. For a future approved fast probe see OPERATIONS.md.
