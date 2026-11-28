#!/usr/bin/env bash
# Mac -> instance: copy xmed_repro/ (and the CelebA zip, first time only) to /workspace on the Vast.ai instance.
#   bash xmed_repro/mac/push.sh HOST PORT          (HOST, PORT: from "vastai ssh-url <id>", e.g. ssh://root@1.2.3.4:41234)
# The CelebA zip comes from the Mac cache, so no Kaggle token is ever copied to the rented machine. Get it once with
#   kaggle datasets download -d jessicali9530/celeba-dataset -p ~/Desktop/GA-ECBM/data_cache
set -euo pipefail
HOST=${1:?HOST}; PORT=${2:?PORT}
HERE=$(cd "$(dirname "$0")/.." && pwd)
CACHE=${CACHE:-$HOME/Desktop/GA-ECBM/data_cache}
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new"
rsync -az --delete --exclude __pycache__ --exclude '*.pyc' -e "$SSH" "$HERE/" "root@$HOST:/workspace/xmed_repro/"
echo "code copied to /workspace/xmed_repro"
if $SSH "root@$HOST" test -f /workspace/data/celeba_root/celeba/SOURCE.json; then
  echo "CelebA already prepared on the instance"
elif [ -f "$CACHE/celeba-dataset.zip" ]; then
  rsync -a --partial --progress -e "$SSH" "$CACHE/celeba-dataset.zip" "root@$HOST:/workspace/"
else
  echo "no $CACHE/celeba-dataset.zip: CelebA jobs will fail until it is copied (see the comment at the top)"
fi
