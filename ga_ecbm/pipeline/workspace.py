"""Layout of the working folder on the machine that trains and scores (WORK, /workspace on a rented instance).

  ECBM/              official clone at d38c43a, patched (ga_ecbm.official.patch)
  data/CUB/          train.pkl, val.pkl, test.pkl, images/   (ga_ecbm.datasets.prepare_cub)
  data/celeba_root/  celeba/ in torchvision's layout          (ga_ecbm.datasets.prepare_celeba)
  runs/<job>/        job_config.json, train.log, exp/ (log.txt, last.ckpt, best checkpoint, TensorBoard),
                     final_weights.pt, train_done.json, score_<split>*.json, cases_<split>_<variant>.npz, ...
"""
import json
from pathlib import Path


def paths(work):
    work = Path(work)
    return {"repo": work / "ECBM", "cub": work / "data" / "CUB", "celeba": work / "data" / "celeba_root",
            "runs": work / "runs"}


def checkpoint_of(run_dir):
    """exp/last.ckpt of a run, or final_weights.pt (network weights only) when the run was copied without it."""
    checkpoint = Path(run_dir) / "exp" / "last.ckpt"
    return checkpoint if checkpoint.exists() else Path(run_dir) / "final_weights.pt"


def celeba_needs_md5_skip(celeba_root):
    """True if the CelebA annotations were rebuilt from the Kaggle CSV mirror (md5 differs from the originals)."""
    source = Path(celeba_root) / "celeba" / "SOURCE.json"
    return source.exists() and not json.loads(source.read_text()).get("md5_ok", False)
