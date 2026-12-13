#!/usr/bin/env bash
# Mac -> instance: the trained weights a scoring-only stage needs (jobs.SCORE_STAGES), from ~/Desktop/GA-ECBM/vast_runs.
#   bash xmed_repro/mac/push_runs.sh HOST PORT STAGE
# Copies runs/<job>/final_weights.pt (network weights, ~0.2 GB each) and job_config.json of every job of the stage;
# nothing else (no scores, no logs), so the instance scores from the weights only. mac/launch.sh calls it for scoring
# stages. Stops if a job has no weights on the Mac. Restartable (rsync --partial).
set -euo pipefail
HOST=${1:?HOST}; PORT=${2:?PORT}; STAGE=${3:?STAGE}
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=${SRC:-$HOME/Desktop/GA-ECBM/vast_runs}
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new"
# job names of the stage (training jobs and timed jobs)
JOBS=$(cd "$HERE/.." && python3 -c "
import sys, jobs
spec = jobs.SCORE_STAGES[sys.argv[1]]
print(' '.join(dict.fromkeys(spec['jobs'] + spec.get('bench', []))))" "$STAGE")
missing=""
for job in $JOBS; do [ -f "$SRC/$job/final_weights.pt" ] || missing="$missing $job"; done
[ -z "$missing" ] || { echo "no final_weights.pt on the Mac for:$missing"; exit 1; }
echo "== weights of $(echo $JOBS | wc -w | tr -d ' ') jobs"
# one folder per job first: the rsync of macOS (openrsync) ignores the "/./" marker of --relative and copied the whole Mac
# path (runs/Users/.../vast_runs/<job>/) on 11/12/2026, so each job is copied into its own folder by name instead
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
