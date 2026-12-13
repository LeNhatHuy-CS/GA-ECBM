#!/usr/bin/env bash
# The only command on the instance: Python packages, checks, then every job of one stage (train + score on val).
#   bash /workspace/code/scripts/vast/start.sh STAGE [run_stage options]   (scripts/vast/launch.sh starts it in the background)
#
# Needs what scripts/vast/push.sh copies from the local bundle: /workspace/code, /workspace/ECBM (official clone at
# d38c43a), /workspace/data/{raw,CUB,celeba_root}, /workspace/wheels (Python packages), the ResNet-101 weights in
# ~/.cache/torch. Nothing is downloaded; PyPI, CodaLab, GitHub and download.pytorch.org are only fallbacks.
# Restartable: run it again after an interruption; finished jobs are skipped, interrupted ones resume.
# START_CHECK_ONLY=1: stop after the checks, no GPU needed (local rehearsal in the same Docker image).
set -euo pipefail
[ -d /opt/conda/bin ] && export PATH="/opt/conda/bin:$PATH"   # SSH sessions do not get the PATH of the Docker image
export LC_ALL=C.UTF-8                                         # the Mac sends its own locale over SSH
STAGE=${1:?usage: start.sh STAGE [run_stage.py options]}
shift
WORK=${WORK:-/workspace}
CODE=$(cd "$(dirname "$0")/../.." && pwd)                # the repository (ga_ecbm/, tests/, kaggle/)
export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"
OFFICIAL_COMMIT=d38c43aeb22a44465aa5344af5a3b7bad72211ae
mkdir -p "$WORK/runs"
exec > >(tee -a "$WORK/runs/start.log") 2>&1
exec 9>"$WORK/runs/.start.lock"
flock -n 9 || { echo "start.sh is already running (log: $WORK/runs/start.log)"; exit 1; }
# stage<N>.exit tells scripts/vast/autopull.sh that this run has ended: remove the one of an earlier run, and write it on every
# end from here on, also when a check fails before the stage (set -e), so that autopull does not wait for ever on an
# instance that bills while doing nothing. Not for the check-only rehearsal, which is no stage.
rm -f "$WORK/runs/stage${STAGE}.exit"
trap 'code=$?; [ "${START_CHECK_ONLY:-0}" = 1 ] || [ -f "$WORK/runs/stage${STAGE}.exit" ] || echo "$code" > "$WORK/runs/stage${STAGE}.exit"' EXIT
step() { echo; echo "== $(date '+%Y-%m-%d %H:%M:%S') $*"; }
command -v python >/dev/null || { echo "no python in PATH"; exit 1; }
step "stage $STAGE on $(hostname), $(python --version)"

step "system tools"
missing=""
for tool in git rsync tmux curl; do command -v "$tool" >/dev/null || missing="$missing $tool"; done
if [ -n "$missing" ]; then
  echo "installing:$missing"
  apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y --no-install-recommends $missing >/dev/null
fi
git config --global --get-all safe.directory 2>/dev/null | grep -qx '\*' || git config --global --add safe.directory '*'

step "Python packages"
if cmp -s "$CODE/requirements.txt" "$WORK/.packages_ok" 2>/dev/null; then
  echo "already installed"
else
  pip_install() { python -m pip install -q --disable-pip-version-check --root-user-action=ignore "$@"; }
  install_all() {                                            # newer pip rejects the metadata of pytorch-lightning 1.6.4
    pip_install "$@" "pip<24.1" && pip_install "$@" -r "$CODE/requirements.txt" \
      && pip_install "$@" --no-deps pytorch-lightning==1.6.4
  }
  if ls "$WORK"/wheels/*.whl >/dev/null 2>&1 && install_all --no-index --find-links "$WORK/wheels"; then
    echo "installed from the wheels copied from the local machine (no PyPI)"
  else
    echo "no usable wheels in $WORK/wheels: installing from PyPI"
    install_all
  fi
  cp "$CODE/requirements.txt" "$WORK/.packages_ok"
fi

step "official code (xmed-lab/ECBM @ ${OFFICIAL_COMMIT:0:7}) + reproduction patch"
if [ ! -d "$WORK/ECBM/.git" ]; then
  echo "not copied from the local machine: cloning from GitHub"
  git clone -q https://github.com/xmed-lab/ECBM.git "$WORK/ECBM"
fi
git -C "$WORK/ECBM" checkout -q --force "$OFFICIAL_COMMIT"
python -m ga_ecbm.official.patch --repo "$WORK/ECBM" --reset

step "ResNet-101 ImageNet weights (official backbone: IMAGENET1K_V2)"
python -W ignore -c "
from torchvision.models import resnet101, ResNet101_Weights
resnet101(weights=ResNet101_Weights.IMAGENET1K_V2); print('ok')"

step "CUB (checks; downloads only missing files)"
python -m ga_ecbm.datasets.prepare_cub --data "$WORK/data" --repo "$WORK/ECBM"

step "CelebA (official draw of 16,883 images, all present)"
python -W ignore -m ga_ecbm.datasets.prepare_celeba --check --out "$WORK/data/celeba_root" --repo "$WORK/ECBM" \
  | grep -v "^Files already downloaded\|^True$\|^Global seed"

step "CPU checks of the code (pytest tests/, about 30 s)"
CLEAN=$(mktemp -d)
git clone -q "$WORK/ECBM" "$CLEAN/ECBM"                     # committed tree = clean official code
(cd "$CODE" && python -W ignore -m pytest -q -p no:cacheprovider tests --official "$CLEAN/ECBM") > "$WORK/runs/tests.log" 2>&1 \
  || { tail -n 30 "$WORK/runs/tests.log"; echo "TESTS FAILED (full log: $WORK/runs/tests.log)"; exit 1; }
tail -n 1 "$WORK/runs/tests.log"
rm -rf "$CLEAN"

step "versions and hardware"
WORK="$WORK" START_CHECK_ONLY="${START_CHECK_ONLY:-0}" python -W ignore - <<'EOF'
import json, os, shutil, sys
import numpy, sklearn, torch, torchvision, pytorch_lightning, torchmetrics
shm = shutil.disk_usage("/dev/shm").total / 2**30
versions = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
            "torchvision": torchvision.__version__, "numpy": numpy.__version__, "scikit-learn": sklearn.__version__,
            "pytorch-lightning": pytorch_lightning.__version__, "torchmetrics": torchmetrics.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "cpus": os.cpu_count(), "shm_gb": round(shm, 1),
            "disk_free_gb": round(shutil.disk_usage(os.environ["WORK"]).free / 2**30)}
print(json.dumps(versions, indent=2))
open(os.path.join(os.environ["WORK"], "runs", "versions.json"), "w").write(json.dumps(versions, indent=2))
assert pytorch_lightning.__version__ == "1.6.4" and numpy.__version__.startswith("1.")
if os.environ["START_CHECK_ONLY"] != "1":
    assert versions["gpus"], "no GPU visible"
    # DataLoader workers pass batches through /dev/shm: about 0.6 GB per job (CUB: 4 workers x 2 batches x 68 MB)
    need = 0.8 * len(versions["gpus"])
    assert shm >= need or os.environ.get("START_IGNORE_SHM") == "1", \
        f"/dev/shm is {shm:.1f} GB, jobs need about {need:.1f} GB: choose another offer (or START_IGNORE_SHM=1)"
    assert versions["disk_free_gb"] >= 15, "less than 15 GB free disk for checkpoints"
EOF

if [ "${START_CHECK_ONLY:-0}" = 1 ]; then
  step "checks done (START_CHECK_ONLY=1, no training)"
  exit 0
fi

# training stages run run_stage (train + validation scoring); scoring-only stages (jobs.SCORE_STAGES, e.g. "test")
# run score_stage on weights pushed from the local machine (scripts/vast/push_runs.sh)
ENTRY=run_stage
python -c "import sys; from ga_ecbm.pipeline import jobs; sys.exit(0 if '$STAGE' in jobs.SCORE_STAGES else 1)" \
  && ENTRY=score_stage
step "stage $STAGE: python -m ga_ecbm.pipeline.$ENTRY $STAGE $*"
set +e
python -m "ga_ecbm.pipeline.$ENTRY" "$STAGE" --work "$WORK" "$@"
code=$?
set -e
echo "$code" > "$WORK/runs/stage${STAGE}.exit"
step "stage $STAGE finished with exit code $code (0 = every job done). Next, locally: scripts/vast/pull.sh, then Destroy"
exit "$code"
