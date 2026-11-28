#!/usr/bin/env bash
# Instance -> Mac: copy /workspace/runs to ~/Desktop/GA-ECBM/vast_runs/ (run before every Destroy).
#   bash xmed_repro/mac/pull.sh HOST PORT [--with-checkpoints]
# Default: logs, configs, TensorBoard, scores, per-case files and final_weights.pt (network weights, about 0.2-0.3 GB
# per run). --with-checkpoints also copies last.ckpt / best checkpoints (with optimizer state, about 2x larger), only
# needed to resume training elsewhere.
set -euo pipefail
HOST=${1:?HOST}; PORT=${2:?PORT}; WITH=${3:-}
DEST=${DEST:-$HOME/Desktop/GA-ECBM/vast_runs}
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new"
mkdir -p "$DEST"
EXCLUDE=(--exclude '*.ckpt')
[ "$WITH" = "--with-checkpoints" ] && EXCLUDE=()
rsync -az --partial --progress ${EXCLUDE[@]+"${EXCLUDE[@]}"} -e "$SSH" "root@$HOST:/workspace/runs/" "$DEST/"
echo "copied to $DEST"
# quick check that every finished job came back with its weights and validation scores
for state in "$DEST"/*/state.json; do
  [ -f "$state" ] || continue
  run=$(dirname "$state")
  if grep -q '"status": "done"' "$state"; then
    [ -f "$run/final_weights.pt" ] && [ -f "$run/score_val.json" ] || echo "MISSING files in $(basename "$run")"
  fi
done
