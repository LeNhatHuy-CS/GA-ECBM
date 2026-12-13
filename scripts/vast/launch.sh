#!/usr/bin/env bash
# Local machine: the only command per stage once the instance runs: copy everything, then start the stage on the instance in
# the background (it keeps running if this machine sleeps or the connection drops). Only the start command is put in the
# background (in braces), so that SSH returns at once instead of waiting for the whole stage.
#   bash scripts/vast/launch.sh HOST PORT STAGE
# Then: scripts/vast/status.sh HOST PORT to follow; at the end scripts/vast/pull.sh HOST PORT, then Destroy the instance.
# START_ENV="START_CHECK_ONLY=1": variables for start.sh (scripts/vast/rehearse.sh uses it); for the test split, START_ENV=
# "ALLOW_TEST_SCORING=1", set by hand only after the explicit approval for test scoring.
# START_ARGS="--per-gpu 3": options for run_stage.py / score_stage.py.
# Scoring-only stages (jobs.SCORE_STAGES): the trained weights are pushed first (scripts/vast/push_runs.sh).
set -euo pipefail
HOST=${1:?HOST}; PORT=${2:?PORT}; STAGE=${3:?STAGE}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
bash "$HERE/push.sh" "$HOST" "$PORT"
if (cd "$REPO" && python3 -c "import sys; from ga_ecbm.pipeline import jobs; sys.exit(0 if sys.argv[1] in jobs.SCORE_STAGES else 1)" "$STAGE"); then
  bash "$HERE/push_runs.sh" "$HOST" "$PORT" "$STAGE"
fi
ssh -p "$PORT" -o StrictHostKeyChecking=accept-new "root@$HOST" \
  "mkdir -p /workspace/runs && { ${START_ENV:-} nohup setsid bash /workspace/code/scripts/vast/start.sh $STAGE ${START_ARGS:-} > /workspace/runs/start.nohup 2>&1 < /dev/null & }"
echo "stage $STAGE started (instance log: /workspace/runs/start.log)"
echo "follow with: bash $HERE/status.sh $HOST $PORT"
