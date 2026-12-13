#!/usr/bin/env bash
# Local machine: where the stage is on the instance: end of start.log, every job (epochs, s/epoch, last val numbers), the last
# progress line of every scoring task (score_<stage>_<variants>.out), GPUs.
#   bash scripts/vast/status.sh HOST PORT
set -euo pipefail
HOST=${1:?HOST}; PORT=${2:?PORT}
ssh -p "$PORT" -o StrictHostKeyChecking=accept-new "root@$HOST" '
export PATH=/opt/conda/bin:$PATH
tail -n 12 /workspace/runs/start.log 2>/dev/null || cat /workspace/runs/start.nohup 2>/dev/null
echo
[ -d /workspace/runs ] && (cd /workspace/code && python -m ga_ecbm.pipeline.status --work /workspace 2>/dev/null | tail -n 40)
echo
# scoring stages: last line of every task started in the last 2 days (progress about once a minute)
for f in $(find /workspace/runs -mindepth 2 -maxdepth 2 -name "score_*_*.out" -mtime -2 2>/dev/null | sort); do
  echo "$(basename "$f" .out): $(tail -n 1 "$f" | cut -c1-150)"
done
echo
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null
for f in /workspace/runs/stage*.exit; do [ -f "$f" ] && echo "$(basename "$f"): exit code $(cat "$f")"; done
df -h /workspace | tail -n 1
true'
