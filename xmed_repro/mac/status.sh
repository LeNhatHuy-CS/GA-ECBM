#!/usr/bin/env bash
# Mac: where the stage is on the instance: end of start.log, every job (epochs, s/epoch, last val numbers), GPUs.
#   bash xmed_repro/mac/status.sh HOST PORT
set -euo pipefail
HOST=${1:?HOST}; PORT=${2:?PORT}
ssh -p "$PORT" -o StrictHostKeyChecking=accept-new "root@$HOST" '
export PATH=/opt/conda/bin:$PATH
tail -n 12 /workspace/runs/start.log 2>/dev/null || cat /workspace/runs/start.nohup 2>/dev/null
echo
[ -d /workspace/runs ] && python /workspace/xmed_repro/status.py --work /workspace 2>/dev/null | tail -n 40
echo
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null
for f in /workspace/runs/stage*.exit; do [ -f "$f" ] && echo "$(basename "$f"): exit code $(cat "$f")"; done
df -h /workspace | tail -n 1
true'
