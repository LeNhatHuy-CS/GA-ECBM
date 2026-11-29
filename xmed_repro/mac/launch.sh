#!/usr/bin/env bash
# Mac: the only command per stage once the instance runs: copy everything, then start the stage on the instance in
# the background (it keeps running if this Mac sleeps or the connection drops). Only the start command is put in the
# background (in braces), so that SSH returns at once instead of waiting for the whole stage.
#   bash xmed_repro/mac/launch.sh HOST PORT STAGE
# Then: mac/status.sh HOST PORT to follow; at the end mac/pull.sh HOST PORT, then Destroy the instance.
# START_ENV="START_CHECK_ONLY=1": variables for start.sh (mac/rehearse.sh uses it).
set -euo pipefail
HOST=${1:?HOST}; PORT=${2:?PORT}; STAGE=${3:?STAGE}
HERE=$(cd "$(dirname "$0")" && pwd)
bash "$HERE/push.sh" "$HOST" "$PORT"
ssh -p "$PORT" -o StrictHostKeyChecking=accept-new "root@$HOST" \
  "mkdir -p /workspace/runs && { ${START_ENV:-} nohup setsid bash /workspace/xmed_repro/start.sh $STAGE > /workspace/runs/start.nohup 2>&1 < /dev/null & }"
echo "stage $STAGE started (instance log: /workspace/runs/start.log)"
echo "follow with: bash $HERE/status.sh $HOST $PORT"
