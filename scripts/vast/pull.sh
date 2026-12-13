#!/usr/bin/env bash
# Instance -> local: copy /workspace/runs to ROOT/vast_runs/ (run before every Destroy).
#   bash scripts/vast/pull.sh HOST PORT [--with-checkpoints]
# Default: logs, configs, TensorBoard, scores, per-case files and final_weights.pt (network weights, about 0.2-0.3 GB
# per run). --with-checkpoints also copies last.ckpt / best checkpoints (with optimizer state, about 2x larger), only
# needed to resume training elsewhere.
# PULL_STAGE=test (set by scripts/vast/autopull.sh): a scoring stage also gets every output file of every task checked
# (scripts/vast/check_pull.py). Each problem is printed as a "MISSING" line; autopull.sh then does not Destroy the instance.
set -euo pipefail
HOST=${1:?HOST}; PORT=${2:?PORT}; WITH=${3:-}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$(dirname "$0")/../.." && pwd)            # the repository
ROOT=${ROOT:-$(dirname "$REPO")}                      # folder that holds the repository, the bundle and the pulled runs
DEST=${DEST:-$ROOT/vast_runs}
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
# scoring stages: the weights and val scores above are already locally, so check the outputs of the stage itself
if [ -n "${PULL_STAGE:-}" ]; then
  python3 "$HERE/check_pull.py" "$PULL_STAGE" "$DEST" || true
fi
