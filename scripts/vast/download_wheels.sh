#!/usr/bin/env bash
# Local machine (Docker running): download the Linux wheels that start.sh installs, so that the instance needs no PyPI
# (PyPI can be slow or blocked depending on where the rented machine is). About 150 MB, in BUNDLE/wheels.
#   bash scripts/vast/download_wheels.sh            (scripts/vast/build_bundle.sh runs it)
# Runs inside the instance image itself: pip resolves requirements.txt against what the image already has (torch,
# torchvision, ...), so exactly the packages that the instance would download are fetched; then the offline install
# is tried in a fresh container of the same image.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)            # the repository
ROOT=${ROOT:-$(dirname "$REPO")}                      # folder that holds the repository, the bundle and the pulled runs
BUNDLE=${BUNDLE:-$ROOT/vast_bundle}
IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
INSTALL="python -m pip install --disable-pip-version-check --root-user-action=ignore"
DOWNLOAD="python -m pip download --disable-pip-version-check"
rm -rf "$BUNDLE/wheels.part" && mkdir -p "$BUNDLE/wheels.part"
docker run --rm --platform linux/amd64 -v "$REPO/requirements.txt:/req.txt:ro" -v "$BUNDLE/wheels.part:/wheels" \
  "$IMAGE" bash -c "
set -euo pipefail
$INSTALL -q 'pip<24.1'                                              # the pip that start.sh uses
$DOWNLOAD -q --no-deps -d /wheels 'pip<24.1' pytorch-lightning==1.6.4
$INSTALL -q --dry-run --report /tmp/report.json -r /req.txt        # what the image is missing
python -c 'import json; r = json.load(open(\"/tmp/report.json\"));
print(\"\\n\".join(p[\"metadata\"][\"name\"] + \"==\" + p[\"metadata\"][\"version\"] for p in r[\"install\"]))' > /tmp/missing.txt
$DOWNLOAD -q --no-deps -d /wheels -r /tmp/missing.txt
cp /tmp/missing.txt /wheels/MISSING_IN_IMAGE.txt
echo \"\$(wc -l < /tmp/missing.txt) packages + pip + pytorch-lightning\""
echo "== offline install in a fresh container"
docker run --rm --platform linux/amd64 --network none -v "$REPO/requirements.txt:/req.txt:ro" \
  -v "$BUNDLE/wheels.part:/wheels:ro" "$IMAGE" bash -c "
set -euo pipefail
OFF='--no-index --find-links /wheels'
$INSTALL -q \$OFF 'pip<24.1'
$INSTALL -q \$OFF -r /req.txt
$INSTALL -q \$OFF --no-deps pytorch-lightning==1.6.4
python -W ignore -c 'import numpy, sklearn, pandas, tensorboard, torchmetrics, pytorch_lightning as pl; print(\"offline install ok:\", pl.__version__, numpy.__version__)'"
rm -rf "$BUNDLE/wheels" && mv "$BUNDLE/wheels.part" "$BUNDLE/wheels"
du -sh "$BUNDLE/wheels"
