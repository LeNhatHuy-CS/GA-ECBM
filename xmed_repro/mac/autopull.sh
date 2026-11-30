#!/usr/bin/env bash
# Mac, in the background: wait until a stage has finished on the instance, then pull its results (mac/pull.sh), so
# that they are on the Mac even when nobody is watching. Needs no Claude session, only this Mac awake and online.
#   nohup bash xmed_repro/mac/autopull.sh HOST PORT STAGE [INSTANCE_ID] > ~/Desktop/GA-ECBM/vast_runs/autopull_stageN.log 2>&1 &
# Checks every 5 minutes for /workspace/runs/stage<N>.exit. After the pull, the instance logs of the stage (start.log,
# tests.log, versions.json, stage<N>.*) are also kept in vast_runs/stage<N>_logs/ (the next stage overwrites start.log).
# Billing: by default nothing is done on Vast. With INSTANCE_ID and AUTO_DESTROY=1 (user's choice since 30/11: destroy
# as soon as the results are safely on the Mac) the instance is destroyed after a complete pull; with AUTO_STOP=1 it
# is only stopped (GPU billing ends, the disk stays). An incomplete pull never stops or destroys anything.
set -uo pipefail
HOST=${1:?HOST}; PORT=${2:?PORT}; STAGE=${3:?STAGE}; INSTANCE=${4:-}
HERE=$(cd "$(dirname "$0")" && pwd)
DEST=${DEST:-$HOME/Desktop/GA-ECBM/vast_runs}
SSH=(ssh -p "$PORT" -o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new "root@$HOST")
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }

say "waiting for stage $STAGE on $HOST:$PORT (checks every 5 min)"
while true; do
  code=$("${SSH[@]}" "cat /workspace/runs/stage$STAGE.exit 2>/dev/null" 2>/dev/null | grep -E '^[0-9]+$' | tail -1)
  [ -n "$code" ] && break
  sleep 300
done
say "stage $STAGE finished on the instance (exit $code); pulling"

ok=""
for attempt in 1 2 3 4 5; do
  if bash "$HERE/pull.sh" "$HOST" "$PORT" > "$DEST/autopull_stage${STAGE}_pull.log" 2>&1; then
    if grep -q "MISSING" "$DEST/autopull_stage${STAGE}_pull.log"; then
      say "pull attempt $attempt: files missing"; grep MISSING "$DEST/autopull_stage${STAGE}_pull.log"
    else
      ok=1; break
    fi
  else
    say "pull attempt $attempt failed: $(tail -n 2 "$DEST/autopull_stage${STAGE}_pull.log" | tr '\n' ' ')"
  fi
  sleep 60
done

mkdir -p "$DEST/stage${STAGE}_logs"
for f in start.log tests.log versions.json "stage$STAGE.log" "stage$STAGE.exit" "stage${STAGE}_summary.json"; do
  [ -f "$DEST/$f" ] && cp "$DEST/$f" "$DEST/stage${STAGE}_logs/"
done

if [ -z "$ok" ]; then
  say "PULL INCOMPLETE: nothing stopped on Vast; see $DEST/autopull_stage${STAGE}_pull.log"
  exit 1
fi
say "pull complete: $(du -sh "$DEST" | cut -f1) in $DEST"

if [ "${AUTO_DESTROY:-0}" = 1 ] && [ -n "$INSTANCE" ]; then
  bash "$HERE/vast.sh" destroy "$INSTANCE" && say "instance $INSTANCE destroyed (billing ended)"
elif [ "${AUTO_STOP:-0}" = 1 ] && [ -n "$INSTANCE" ]; then
  VAST=${VAST:-$HOME/Desktop/GA-ECBM/.venv_vast/bin/vastai}
  "$VAST" stop instance "$INSTANCE" < /dev/null && say "instance $INSTANCE stopped (GPU billing ended; Destroy still to do)"
else
  say "instance left running (AUTO_STOP not set): Destroy it after checking the results"
fi
