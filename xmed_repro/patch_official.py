"""Apply the reproduction edits to a clean clone of xmed-lab/ECBM at commit d38c43a and copy the overlay files.

Usage: python patch_official.py --repo /workspace/ECBM [--reset]

Every edit replaces an exact string and asserts how many times it occurs, so a different commit fails loudly instead of
being patched halfway. The model code (networks/, loss.py, LitModel.py, GradientInference.py) is not edited.

| file | edit | why |
|---|---|---|
| main.py | CUDA_VISIBLE_DEVICES="0" -> setdefault | run_stage.py gives each job its own GPU |
| main.py | `from LitModel import LitModel` -> repro factory | ECBM (official class), its ablation or GA-ECBM |
| main.py | job config JSON (ECBM_JOB_CONFIG) applied after configs/<dataset>.json | the dataset JSON overrides every CLI flag, so seed / epochs / variant / resume come from a per-job file |
| main.py | exp dir from ECBM_EXP_DIR | default ./exp/<timestamp> collides when jobs start in the same second |
| main.py | CelebA: seed_everything(run seed) after get_dataset | data/celeba.py calls seed_everything(42): keeps the official split, then gives each seed its own init and batch order (without this every CelebA seed is the same run) |
| main.py | save_top_k from args (job: 1) + LearningRateMonitor | disk; LR drops are logged |
| main.py | trainer.test only if ECBM_RUN_TEST=1 | the test split is scored separately, only after explicit approval |
| data/data_util.py | CUB / CelebA / AWA2 dirs from env | |
| data/celeba.py | download=False | Google Drive quota; prepare_celeba.py builds the folder |
| data/celeba.py, data/cub.py | num_workers from ECBM_NUM_WORKERS (default: official 8 / 4) | CPU count of the instance |
| configs/celeba_inference.json | "cuda:2" -> "cuda:0" | only GPU visible to a job |
"""
import argparse
import os
import shutil
import subprocess
from pathlib import Path

OFFICIAL_COMMIT = "d38c43aeb22a44465aa5344af5a3b7bad72211ae"
OVERLAY = Path(__file__).resolve().parent / "overlay"
OVERLAY_FILES = ("repro_variants.py", "ga_ecbm_xmed.py", "repro_litmodels.py", "compat_run.py")
MARK = "# [repro]"

EDITS = {
    "main.py": [
        ('os.environ["CUDA_VISIBLE_DEVICES"]="0"',
         f'os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  {MARK} run_stage.py sets one GPU per job', 1),
        ("from LitModel import LitModel",
         f"from repro_litmodels import build_litmodel as LitModel  {MARK} official ECBM, its ablation or GA-ECBM", 1),
        ("    args.update(json.load(fp=f))\nargs=Namespace(**args)",
         "    args.update(json.load(fp=f))\n"
         f"if os.environ.get(\"ECBM_JOB_CONFIG\"):  {MARK} per-job values (seed, epochs, variant, resume)\n"
         "    with open(os.environ[\"ECBM_JOB_CONFIG\"]) as f:\n"
         "        args.update(json.load(fp=f))\n"
         "args=Namespace(**args)", 1),
        ('    exp_dir = os.path.join("./exp", uuid)',
         f'    exp_dir = os.environ.get("ECBM_EXP_DIR") or os.path.join("./exp", uuid)  {MARK} one folder per job', 1),
        ("    train_loader,val_loader, test_loader=get_dataset(args)\n",
         "    train_loader,val_loader, test_loader=get_dataset(args)\n"
         f"    if args.dataset == \"celeba\":  {MARK} data/celeba.py reseeds with 42: keep its split, reseed with the run seed\n"
         "        seed_everything(args.random_seed, workers=True)\n", 1),
        ("from pytorch_lightning.callbacks import ModelCheckpoint\n",
         f"from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor  {MARK}\n", 1),
        ("ModelCheckpoint(dirpath=args.exp_dir, save_top_k=5, save_last=True, monitor=monitor_,mode=mode_)",
         "ModelCheckpoint(dirpath=args.exp_dir, save_top_k=int(getattr(args, \"save_top_k\", 5)), save_last=True, "
         f"monitor=monitor_,mode=mode_),\n                    LearningRateMonitor(logging_interval=\"epoch\")  {MARK}", 1),
        ("    trainer.test(model=model,ckpt_path=None,dataloaders=test_loader)",
         f"    if os.environ.get(\"ECBM_RUN_TEST\") == \"1\":  {MARK} test split only with explicit approval\n"
         "        trainer.test(model=model,ckpt_path=None,dataloaders=test_loader)", 1),
    ],
    "data/data_util.py": [
        ('CUB_DATA_DIR = "/home/xxucb/data/pcbm_dataset/CUB"',
         f'CUB_DATA_DIR = os.environ.get("CUB_DATA_DIR", "/home/xxucb/data/pcbm_dataset/CUB")  {MARK}', 1),
        ("AWA2_DATA_DIR='/home/xxucb/data/pcbm_dataset/Animals_with_Attributes2'",
         "AWA2_DATA_DIR=os.environ.get(\"AWA2_DATA_DIR\", '/home/xxucb/data/pcbm_dataset/Animals_with_Attributes2')"
         f"  {MARK}", 1),
        ('CELEBA_DATA_DIR = "/home/xxucb/data/pcbm_dataset/celeba"',
         f'CELEBA_DATA_DIR = os.environ.get("CELEBA_DATA_DIR", "/home/xxucb/data/pcbm_dataset/celeba")  {MARK}', 1),
    ],
    "data/celeba.py": [
        ("download=True,", f"download=False,  {MARK} folder built by prepare_celeba.py", 5),
        ("num_workers=8,", f"num_workers=int(os.environ.get(\"ECBM_NUM_WORKERS\", 8)),  {MARK}", 3),
    ],
    "data/cub.py": [
        ("num_workers=4)", f"num_workers=int(os.environ.get(\"ECBM_NUM_WORKERS\", 4)))  {MARK}", 2),
    ],
    "configs/celeba_inference.json": [
        ('"device": "cuda:2",', '"device": "cuda:0",', 1),
    ],
}


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def patch(repo, reset=False):
    repo = Path(repo)
    head = git(repo, "rev-parse", "HEAD").strip()
    # Kaggle notebooks write the official files themselves (no clone), check every file against the blob of d38c43a,
    # commit them locally and pass that local commit here
    expected = os.environ.get("ECBM_VERIFIED_COMMIT", OFFICIAL_COMMIT)
    assert head == expected, f"{repo} is at {head}, expected {expected}"
    if reset:
        git(repo, "checkout", "--force", "--", ".")
        for name in OVERLAY_FILES:
            (repo / name).unlink(missing_ok=True)
    dirty = git(repo, "status", "--porcelain", "--untracked-files=no").strip()
    if dirty:
        raise SystemExit(f"{repo} has local changes (already patched?). Run with --reset to start from the commit.")
    for name, edits in EDITS.items():
        path = repo / name
        text = path.read_text()
        for old, new, count in edits:
            found = text.count(old)
            assert found == count, f"{name}: expected {count} x {old!r}, found {found}"
            text = text.replace(old, new)
        path.write_text(text)
    for name in OVERLAY_FILES:
        shutil.copy2(OVERLAY / name, repo / name)
    diff = git(repo, "diff")
    (repo / "REPRO_PATCH.diff").write_text(diff)
    return diff


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True)
    parser.add_argument("--reset", action="store_true", help="discard previous edits and overlay files first")
    options = parser.parse_args()
    diff = patch(options.repo, options.reset)
    changed = sorted({line[6:] for line in diff.splitlines() if line.startswith("+++ b/")})
    print(f"patched {len(changed)} official files: {', '.join(changed)}; overlay: {', '.join(OVERLAY_FILES)}")
