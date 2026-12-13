#!/usr/bin/env bash
# Local -> instance: the trained weights a scoring-only stage needs (jobs.SCORE_STAGES), from ROOT/vast_runs.
#   bash scripts/vast/push_runs.sh HOST PORT STAGE
# Copies runs/<job>/final_weights.pt (network weights, ~0.2 GB each) and job_config.json of every job of the stage;
# nothing else (no scores, no logs), so the instance scores from the weights only. scripts/vast/launch.sh calls it for scoring
# stages. Stops if a job has no weights locally. Restartable (rsync --partial).
set -euo pipefail
HOST=${1:?HOST}; PORT=${2:?PORT}; STAGE=${3:?STAGE}
REPO=$(cd "$(dirname "$0")/../.." && pwd)            # the repository
ROOT=${ROOT:-$(dirname "$REPO")}                      # folder that holds the repository, the bundle and the pulled runs
SRC=${SRC:-$ROOT/vast_runs}
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new"
# job names of the stage (training jobs and timed jobs)
JOBS=$(cd "$REPO" && python3 -c "
import sys
from ga_ecbm.pipeline import jobs
spec = jobs.SCORE_STAGES[sys.argv[1]]
print(' '.join(dict.fromkeys(spec['jobs'] + spec.get('bench', []))))" "$STAGE")
missing=""
for job in $JOBS; do [ -f "$SRC/$job/final_weights.pt" ] || missing="$missing $job"; done
[ -z "$missing" ] || { echo "no final_weights.pt locally for:$missing"; exit 1; }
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
