#!/usr/bin/env bash
# Local machine, in the background: wait until a stage has finished on the instance, then pull its results (scripts/vast/pull.sh), so
# that they are locally even when nobody is watching. Needs only this machine awake and online.
#   nohup bash scripts/vast/autopull.sh HOST PORT STAGE [INSTANCE_ID] > ROOT/vast_runs/autopull_stageN.log 2>&1 &
# Checks every 5 minutes for /workspace/runs/stage<N>.exit. After the pull, the instance logs of the stage (start.log,
# tests.log, versions.json, stage<N>.* or score_<N>.*) are also kept in vast_runs/stage<N>_logs/ (the next stage
# overwrites start.log). Scoring stages (e.g. "test") get every output file checked (pull.sh -> check_pull.py).
# Billing: by default nothing is done on Vast. With INSTANCE_ID and AUTO_DESTROY=1 the instance is destroyed after a
# complete pull; with AUTO_STOP=1 it is only stopped (GPU billing ends, the disk stays). An incomplete pull never
# destroys anything: with AUTO_DESTROY=1 or AUTO_STOP=1 the instance is stopped instead, so that it does not bill the
# GPU while nobody looks, and its disk keeps what could not be pulled (start it again to rerun or pull).
# While waiting (with INSTANCE_ID): if the Vast credit falls below LOW_CREDIT USD (default 1), what is there is pulled
# once at once (Vast stops the instance when the credit runs out); an instance unreachable for 30 min is reported.
set -uo pipefail
HOST=${1:?HOST}; PORT=${2:?PORT}; STAGE=${3:?STAGE}; INSTANCE=${4:-}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$(dirname "$0")/../.." && pwd)            # the repository
ROOT=${ROOT:-$(dirname "$REPO")}                      # folder that holds the repository, the bundle and the pulled runs
DEST=${DEST:-$ROOT/vast_runs}
VAST=${VAST:-$ROOT/.venv_vast/bin/vastai}
LOW_CREDIT=${LOW_CREDIT:-1}
SSH=(ssh -p "$PORT" -o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new "root@$HOST")
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }
credit() { "$VAST" show user --raw 2>/dev/null | python3 -c 'import json, sys; print(json.load(sys.stdin).get("credit", ""))' 2>/dev/null || true; }

say "waiting for stage $STAGE on $HOST:$PORT (checks every 5 min)"
unreachable=0; early_pull=""
while true; do
  answer=$("${SSH[@]}" "echo up; cat /workspace/runs/stage$STAGE.exit 2>/dev/null" 2>/dev/null)
  code=$(echo "$answer" | grep -E '^[0-9]+$' | tail -1)
  [ -n "$code" ] && break
  if echo "$answer" | grep -q '^up$'; then
    unreachable=0
  else
    unreachable=$((unreachable + 1))
    [ "$unreachable" = 6 ] && say "instance unreachable for 30 min (stopped by Vast for lack of credit? check: bash $HERE/vast.sh list); still waiting"
  fi
  if [ -n "$INSTANCE" ] && [ -z "$early_pull" ]; then
    left=$(credit)
    if [ -n "$left" ] && python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) < float(sys.argv[2]) else 1)" "$left" "$LOW_CREDIT"; then
      early_pull=1
      say "Vast credit $left USD < $LOW_CREDIT USD: pulling what is there now (top up to let the stage finish)"
      bash "$HERE/pull.sh" "$HOST" "$PORT" > "$DEST/autopull_stage${STAGE}_early_pull.log" 2>&1 \
        && say "early pull done" || say "early pull failed: see $DEST/autopull_stage${STAGE}_early_pull.log"
    fi
  fi
  sleep 300
done
if [ "$code" = 0 ]; then
  say "stage $STAGE finished on the instance (exit 0); pulling"
else
  say "stage $STAGE ENDED WITH EXIT CODE $code (a job or task failed, or a check before it); pulling what is there"
fi

ok=""
for attempt in 1 2 3 4 5; do
  if PULL_STAGE="$STAGE" bash "$HERE/pull.sh" "$HOST" "$PORT" > "$DEST/autopull_stage${STAGE}_pull.log" 2>&1; then
    if grep -q "MISSING" "$DEST/autopull_stage${STAGE}_pull.log"; then
      say "pull attempt $attempt: files missing"; grep MISSING "$DEST/autopull_stage${STAGE}_pull.log" | head -n 40
      [ "$code" != 0 ] && break                       # the stage failed: pulling again brings nothing new
    else
      ok=1; break
    fi
  else
    say "pull attempt $attempt failed: $(tail -n 2 "$DEST/autopull_stage${STAGE}_pull.log" | tr '\n' ' ')"
  fi
  sleep 60
done
grep -E "^scoring stage|^failed tasks|^no score_" "$DEST/autopull_stage${STAGE}_pull.log" 2>/dev/null | while read -r line; do say "$line"; done

mkdir -p "$DEST/stage${STAGE}_logs"
for f in start.log tests.log versions.json "stage$STAGE.log" "stage$STAGE.exit" "stage${STAGE}_summary.json" \
         "score_$STAGE.log" "score_${STAGE}_summary.json"; do
  [ -f "$DEST/$f" ] && cp "$DEST/$f" "$DEST/stage${STAGE}_logs/"
done

if [ -z "$ok" ]; then
  say "PULL INCOMPLETE: not destroyed; see $DEST/autopull_stage${STAGE}_pull.log"
  if [ -n "$INSTANCE" ] && { [ "${AUTO_DESTROY:-0}" = 1 ] || [ "${AUTO_STOP:-0}" = 1 ]; }; then
    "$VAST" stop instance "$INSTANCE" < /dev/null \
      && say "instance $INSTANCE STOPPED (GPU billing ended, disk kept): start it to rerun the missing part, or Destroy"
  fi
  exit 1
fi
say "pull complete: $(du -sh "$DEST" | cut -f1) in $DEST"

if [ "${AUTO_DESTROY:-0}" = 1 ] && [ -n "$INSTANCE" ]; then
  bash "$HERE/vast.sh" destroy "$INSTANCE" && say "instance $INSTANCE destroyed (billing ended)"
elif [ "${AUTO_STOP:-0}" = 1 ] && [ -n "$INSTANCE" ]; then
  "$VAST" stop instance "$INSTANCE" < /dev/null && say "instance $INSTANCE stopped (GPU billing ended; Destroy still to do)"
else
  say "instance left running (AUTO_STOP not set): Destroy it after checking the results"
fi
