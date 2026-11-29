#!/usr/bin/env bash
# Mac -> instance: the code (xmed_repro) and the bundle (official code, CUB, CelebA subset, weights, Python wheels),
# about 1.55 GB.
#   bash xmed_repro/mac/push.sh HOST PORT          (HOST, PORT: from "vastai ssh-url <id>", e.g. ssh://root@1.2.3.4:41234)
# Nothing secret is copied (no Kaggle or Vast token). Build the bundle once with mac/build_bundle.sh.
# Restartable: rsync copies only what is missing or changed.
set -euo pipefail
HOST=${1:?HOST}; PORT=${2:?PORT}
HERE=$(cd "$(dirname "$0")/.." && pwd)
BUNDLE=${BUNDLE:-$HOME/Desktop/GA-ECBM/vast_bundle}
[ -f "$BUNDLE/BUNDLE.json" ] || { echo "no $BUNDLE/BUNDLE.json: run bash xmed_repro/mac/build_bundle.sh first"; exit 1; }
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
REMOTE="root@$HOST"

echo "== rsync on the instance"                     # the PyTorch image has none
$SSH "$REMOTE" 'command -v rsync >/dev/null || { apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y --no-install-recommends rsync >/dev/null; }; mkdir -p /workspace/data /root/.cache/torch/hub/checkpoints'

# -rlpt: no owner / group, so the files belong to root on the instance (git refuses repositories of other users)
SYNC=(rsync -rlpt --partial -e "$SSH")
echo "== code"
"${SYNC[@]}" -z --delete --exclude __pycache__ --exclude '*.pyc' "$HERE/" "$REMOTE:/workspace/xmed_repro/"
# the Kaggle code the CPU tests compare with (tests/test_xmed_repro.py reads them from the repository root)
REFS="cub/ga_ecbm.py cub/notebooks/seed42/ga_ecbm_cub_score_kaggle.ipynb"
$SSH "$REMOTE" "mkdir -p /workspace/cub/notebooks/seed42"
for ref in $REFS; do "${SYNC[@]}" -z "$HERE/../$ref" "$REMOTE:/workspace/$ref"; done
echo "== official code"
"${SYNC[@]}" "$BUNDLE/ECBM/" "$REMOTE:/workspace/ECBM/"
echo "== Python wheels"
[ -d "$BUNDLE/wheels" ] && "${SYNC[@]}" --delete "$BUNDLE/wheels/" "$REMOTE:/workspace/wheels/"
echo "== weights"
"${SYNC[@]}" "$BUNDLE/torch_home/hub/checkpoints/" "$REMOTE:/root/.cache/torch/hub/checkpoints/"
echo "== data: CUB 1.1 GB + CelebA 0.2 GB (several minutes, depends on the upload speed of this network)"
started=$(date +%s)
for attempt in 1 2 3 4 5 6; do                 # a dropped connection resumes where it stopped (--partial)
  if "${SYNC[@]}" --stats --exclude 'CUB_200_2011/segmentations' --exclude 'CUB_200_2011/attributes' \
       --exclude 'CUB_200_2011/parts' "$BUNDLE/data/" "$REMOTE:/workspace/data/" > /tmp/push_stats.$$ 2>&1; then
    grep -i "total\|sent" /tmp/push_stats.$$ || true; rm -f /tmp/push_stats.$$; break
  fi
  tail -n 2 /tmp/push_stats.$$; echo "data copy interrupted (attempt $attempt/6), resuming in 20 s"; sleep 20
  [ "$attempt" = 6 ] && { echo "data copy failed 6 times"; exit 1; }
done
echo "data pushed in $(( ($(date +%s) - started) / 60 )) min"
