#!/usr/bin/env bash
# Local -> instance: the trained weights a scoring-only stage needs (jobs.SCORE_STAGES), from ROOT/vast_runs.
#   bash scripts/vast/push_runs.sh HOST PORT STAGE
# Copies runs/<job>/final_weights.pt (network weights, ~0.2 GB each) and job_config.json of every job of the stage;
# nothing else (no scores, no logs), so the instance scores from the weights only. scripts/vast/launch.sh calls it for scoring
# stages. A job without weights locally must have them on the instance already (trained there, e.g. the baselines of
# stage 4 before extra_val / extra_test); otherwise it stops. Restartable (rsync --partial).
set -euo pipefail
HOST=${1:?HOST}; PORT=${2:?PORT}; STAGE=${3:?STAGE}
REPO=$(cd "$(dirname "$0")/../.." && pwd)            # the repository
ROOT=${ROOT:-$(dirname "$REPO")}                      # folder that holds the repository, the bundle and the pulled runs
SRC=${SRC:-$ROOT/vast_runs}
# job names of the stage (training jobs and timed jobs)
JOBS=$(cd "$REPO" && python3 -c "
import sys
from ga_ecbm.pipeline import jobs
spec = jobs.SCORE_STAGES[sys.argv[1]]
print(' '.join(dict.fromkeys(spec['jobs'] + spec.get('bench', []))))" "$STAGE")
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new"
local_jobs=""; remote=""; missing=""
for job in $JOBS; do
  if [ -f "$SRC/$job/final_weights.pt" ]; then local_jobs="$local_jobs $job"
  elif $SSH "root@$HOST" "test -f /workspace/runs/$job/final_weights.pt"; then remote="$remote $job"
  else missing="$missing $job"; fi
done
[ -z "$missing" ] || { echo "no final_weights.pt locally or on the instance for:$missing"; exit 1; }
[ -z "$remote" ] || echo "already on the instance (trained there):$remote"
JOBS=$local_jobs
[ -n "$JOBS" ] || { echo "weights pushed (nothing to copy)"; exit 0; }
echo "== weights of $(echo $JOBS | wc -w | tr -d ' ') jobs"
# one folder per job first: the rsync of macOS (openrsync) ignores the "/./" marker of --relative and would copy the
# whole local path (runs/Users/.../vast_runs/<job>/), so each job is copied into its own folder by name instead
$SSH "root@$HOST" "mkdir -p $(for job in $JOBS; do printf '/workspace/runs/%s ' "$job"; done)"
for job in $JOBS; do
  for attempt in 1 2 3; do                     # a dropped connection resumes where it stopped
    rsync -rlpt --partial -e "$SSH" "$SRC/$job/final_weights.pt" "$SRC/$job/job_config.json" \
      "root@$HOST:/workspace/runs/$job/" && break
    echo "copy of $job interrupted (attempt $attempt/3), resuming in 10 s"; sleep 10
    [ "$attempt" = 3 ] && { echo "copy of $job failed"; exit 1; }
  done
done
echo "weights pushed"
