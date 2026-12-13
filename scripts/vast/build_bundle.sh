#!/usr/bin/env bash
# Local machine, once: build ROOT/vast_bundle, everything a rented instance needs except the Python packages, so
# that the instance only installs packages, checks and trains. Safe to run again: finished steps are skipped.
#   bash scripts/vast/build_bundle.sh
#
# Downloads, kept in ROOT/data_cache: the CelebA Kaggle mirror (1.4 GB; Kaggle token of
# ~/.kaggle/access_token, used here only, never copied), CUB from CodaLab (1.2 GB), the official code (GitHub), the
# ResNet-101 ImageNet weights (171 MB).
# Bundle (scripts/vast/push.sh copies about 1.5 GB of it per stage):
#   ECBM/                 clean clone of xmed-lab/ECBM at d38c43a (start.sh patches it on the instance)
#   data/CUB, data/raw    CUB images + the CBM split (relative symlinks; segmentations/attributes/parts not copied)
#   data/celeba_root      lists of all 202,599 images + the 16,883 images the official code draws (184 MB)
#   torch_home            ResNet-101 IMAGENET1K_V2 weights (the official backbone)
#   wheels                Python packages missing in the instance image (scripts/vast/download_wheels.sh, needs Docker)
#   BUNDLE.json           what is inside, with the checks
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$(dirname "$0")/../.." && pwd)            # the repository
ROOT=${ROOT:-$(dirname "$REPO")}                      # folder that holds the repository, the bundle and the pulled runs
CACHE=${CACHE:-$ROOT/data_cache}
BUNDLE=${BUNDLE:-$ROOT/vast_bundle}
VENV=${VENV:-$ROOT/.venv_repro}
COMMIT=d38c43aeb22a44465aa5344af5a3b7bad72211ae
mkdir -p "$CACHE" "$BUNDLE/data"

echo "== Python environment for the preparation and the CPU tests ($VENV)"
if [ ! -x "$VENV/bin/python" ] || ! "$VENV/bin/python" -c "import torch, pytorch_lightning" 2>/dev/null; then
  python3 -m venv "$VENV"
  "$VENV/bin/python" -m pip install -q --disable-pip-version-check "pip<24.1"
  "$VENV/bin/python" -m pip install -q --disable-pip-version-check torch==2.5.1 torchvision==0.20.1 -r "$REPO/requirements.txt"
  "$VENV/bin/python" -m pip install -q --disable-pip-version-check --no-deps pytorch-lightning==1.6.4
fi
PY="$VENV/bin/python"

echo "== official code (xmed-lab/ECBM @ ${COMMIT:0:7})"
[ -d "$BUNDLE/ECBM/.git" ] || git clone -q https://github.com/xmed-lab/ECBM.git "$BUNDLE/ECBM"
git -C "$BUNDLE/ECBM" checkout -q --force "$COMMIT"
[ -z "$(git -C "$BUNDLE/ECBM" status --porcelain)" ] || { echo "$BUNDLE/ECBM is not a clean clone"; exit 1; }

echo "== CUB (CodaLab)"
(cd "$REPO" && "$PY" -s -m ga_ecbm.datasets.prepare_cub --data "$BUNDLE/data" --repo "$BUNDLE/ECBM" --cache "$CACHE/cub_download")

echo "== CelebA (Kaggle mirror; only the images the official code draws)"
ZIP="$CACHE/celeba-dataset.zip"
if [ ! -f "$ZIP" ]; then
  KAGGLE=$(command -v kaggle || echo "$HOME/Library/Python/3.12/bin/kaggle")
  KAGGLE_API_TOKEN="${KAGGLE_API_TOKEN:-$(cat "$HOME/.kaggle/access_token")}" "$KAGGLE" datasets download -d jessicali9530/celeba-dataset -p "$CACHE"
fi
CELEBA_ARGS=(--out "$BUNDLE/data/celeba_root" --repo "$BUNDLE/ECBM")
if [ -f "$BUNDLE/data/celeba_root/celeba/SOURCE.json" ]; then
  (cd "$REPO" && "$PY" -s -W ignore -m ga_ecbm.datasets.prepare_celeba --check "${CELEBA_ARGS[@]}") | grep "CelebA check"
else
  (cd "$REPO" && "$PY" -s -W ignore -m ga_ecbm.datasets.prepare_celeba --zip "$ZIP" "${CELEBA_ARGS[@]}") | grep -v "^Files already\|^True$\|^Global seed"
fi

echo "== ResNet-101 weights"
TORCH_HOME="$BUNDLE/torch_home" "$PY" -I -W ignore -c "
from torchvision.models import resnet101, ResNet101_Weights
resnet101(weights=ResNet101_Weights.IMAGENET1K_V2); print('ok')"

echo "== Python wheels for the instance (in the instance image, with Docker)"
if [ -f "$BUNDLE/wheels/MISSING_IN_IMAGE.txt" ] && cmp -s "$REPO/requirements.txt" "$BUNDLE/wheels/REQUIREMENTS.txt"; then
  echo "already downloaded"
elif docker info >/dev/null 2>&1; then
  BUNDLE="$BUNDLE" bash "$HERE/download_wheels.sh" && cp "$REPO/requirements.txt" "$BUNDLE/wheels/REQUIREMENTS.txt"
else
  echo "Docker is not running: no wheels, the instance will install from PyPI (start Docker Desktop and run again)"
fi

echo "== CPU tests (pytest tests/)"
(cd "$REPO" && "$PY" -m pytest -q -p no:cacheprovider tests --official "$BUNDLE/ECBM") > "$BUNDLE/tests.log" 2>&1 \
  || { tail -n 30 "$BUNDLE/tests.log"; echo "TESTS FAILED"; exit 1; }
tail -n 1 "$BUNDLE/tests.log"

echo "== BUNDLE.json"
BUNDLE="$BUNDLE" CODE="$REPO" "$PY" -I - <<'EOF'
import hashlib, json, os, subprocess, time
from pathlib import Path
bundle, code = Path(os.environ["BUNDLE"]), Path(os.environ["CODE"])
weights = bundle / "torch_home/hub/checkpoints/resnet101-cd907fc2.pth"
sha = hashlib.sha256(weights.read_bytes()).hexdigest()
assert sha.startswith("cd907fc2"), "weights hash differs from the torchvision file name"
def size(path, skip=()):
    files = [p for p in Path(path).rglob("*") if p.is_file() and not any(s in p.parts for s in skip)]
    return {"files": len(files), "mb": round(sum(p.stat().st_size for p in files) / 2**20)}
git = lambda *a: subprocess.run(["git", "-C", str(code), *a], capture_output=True, text=True).stdout.strip()
celeba = json.loads((bundle / "data/celeba_root/celeba/SOURCE.json").read_text())
report = {
    "built": time.strftime("%Y-%m-%d %H:%M:%S"),
    "code_commit": git("rev-parse", "--short", "HEAD") + (" + local changes" if git("status", "--porcelain") else ""),
    "official_commit": subprocess.run(["git", "-C", str(bundle / "ECBM"), "rev-parse", "HEAD"],
                                      capture_output=True, text=True).stdout.strip(),
    "cub_checks": json.loads((bundle / "data/CUB/CHECKS.json").read_text()),
    "celeba": {k: celeba[k] for k in ("n_listed", "n_images", "images_bytes", "split", "identity")},
    "weights": {"file": weights.name, "sha256": sha},
    "copied_by_push": {"ECBM": size(bundle / "ECBM"),
                       "cub": size(bundle / "data/raw", skip=("segmentations", "attributes", "parts")),
                       "celeba": size(bundle / "data/celeba_root"), "weights": size(bundle / "torch_home"),
                       "wheels": size(bundle / "wheels")},
}
(bundle / "BUNDLE.json").write_text(json.dumps(report, indent=2))
total = sum(v["mb"] for v in report["copied_by_push"].values())
print(json.dumps(report["copied_by_push"]), f"-> about {total / 1024:.2f} GB per stage")
EOF
echo "bundle ready: $BUNDLE"
