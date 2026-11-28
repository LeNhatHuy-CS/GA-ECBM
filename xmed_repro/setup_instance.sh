#!/usr/bin/env bash
# One-time setup of a Vast.ai instance (image pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime), about 10 minutes.
#   bash /workspace/xmed_repro/setup_instance.sh
# Needs: this folder at /workspace/xmed_repro (mac/push.sh copies it) and, for CelebA, /workspace/celeba-dataset.zip
# (mac/push.sh copies it from the Mac cache). Safe to run again: finished steps are skipped.
set -euo pipefail
WORK=${WORK:-/workspace}
HERE=$(cd "$(dirname "$0")" && pwd)
OFFICIAL_COMMIT=d38c43aeb22a44465aa5344af5a3b7bad72211ae
cd "$WORK"

echo "== system tools"
missing=""
for tool in git rsync tmux curl; do command -v "$tool" >/dev/null || missing="$missing $tool"; done
if [ -n "$missing" ]; then apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y $missing >/dev/null; fi

echo "== Python packages"
python -m pip install -q --disable-pip-version-check "pip<24.1"
python -m pip install -q --disable-pip-version-check -r "$HERE/requirements.txt"
python -m pip install -q --disable-pip-version-check --no-deps pytorch-lightning==1.6.4

echo "== official code (xmed-lab/ECBM @ ${OFFICIAL_COMMIT:0:7}) + reproduction patch"
[ -d ECBM/.git ] || git clone -q https://github.com/xmed-lab/ECBM.git ECBM
git -C ECBM checkout -q --force "$OFFICIAL_COMMIT"
python "$HERE/patch_official.py" --repo ECBM --reset

echo "== ImageNet weights of ResNet-101 (downloaded once, before jobs start in parallel)"
python -c "from torchvision.models import resnet101, ResNet101_Weights; resnet101(weights=ResNet101_Weights.IMAGENET1K_V2)"

echo "== CUB"
python "$HERE/prepare_cub.py" --data "$WORK/data" --repo ECBM

echo "== CelebA"
if [ -f "$WORK/data/celeba_root/celeba/SOURCE.json" ]; then
  echo "already prepared"
elif [ -f "$WORK/celeba-dataset.zip" ]; then
  python "$HERE/prepare_celeba.py" --zip "$WORK/celeba-dataset.zip" --out "$WORK/data/celeba_root"
  rm -f "$WORK/celeba-dataset.zip"
else
  echo "SKIPPED: $WORK/celeba-dataset.zip not found (run mac/push.sh with the zip, then this script again)"
fi

echo "== versions and hardware"
WORK="$WORK" python -W ignore - <<'EOF'
import json, os, shutil, sys
import numpy, sklearn, torch, torchvision, pytorch_lightning, torchmetrics
versions = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
            "torchvision": torchvision.__version__, "numpy": numpy.__version__, "scikit-learn": sklearn.__version__,
            "pytorch-lightning": pytorch_lightning.__version__, "torchmetrics": torchmetrics.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "cpus": os.cpu_count(), "disk_free_gb": round(shutil.disk_usage(os.environ["WORK"]).free / 2**30)}
print(json.dumps(versions, indent=2))
assert pytorch_lightning.__version__ == "1.6.4"
runs = os.path.join(os.environ["WORK"], "runs")
os.makedirs(runs, exist_ok=True)
open(os.path.join(runs, "versions.json"), "w").write(json.dumps(versions, indent=2))
EOF
echo "setup done. Next: tmux new -s repro, then python $HERE/run_stage.py 1"
