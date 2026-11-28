"""Train one job with the patched official main.py; resumes from exp/last.ckpt if the job was interrupted.

Usage: python run_job.py JOB [--work /workspace] [--num-workers N] [--print-config]

Layout under --work (mac/push.sh copies it, start.sh checks it):
  ECBM/              official clone at d38c43a, patched (patch_official.py)
  data/CUB/          train.pkl, val.pkl, test.pkl, images/   (prepare_cub.py)
  data/celeba_root/  celeba/ in torchvision's layout          (prepare_celeba.py)
  runs/<job>/        job_config.json, train.log, exp/ (log.txt, last.ckpt, best checkpoint, TensorBoard),
                     final_weights.pt (network weights only, for download), train_done.json
The GPU is the one in CUDA_VISIBLE_DEVICES (run_stage.py sets it).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import jobs  # noqa: E402
from repro_variants import expand  # noqa: E402  (jobs.py put overlay/ on sys.path)


def paths(work):
    work = Path(work)
    return {"repo": work / "ECBM", "cub": work / "data" / "CUB", "celeba": work / "data" / "celeba_root",
            "runs": work / "runs"}


def job_config(job, epochs, exp_dir):
    """Values written over configs/<dataset>.json by the patched main.py (ECBM_JOB_CONFIG)."""
    last = exp_dir / "last.ckpt"
    config = {
        "random_seed": job.seed,
        "epochs": epochs,
        "repro_variant": job.variant,
        "repro_job": job.name,
        "save_top_k": 1,                 # official: 5 (disk); last.ckpt is the checkpoint we score, as before
        "enable_progress_bar": False,
        "resume_from_checkpoint": str(last) if last.exists() else None,
        **dict(job.trainer),
    }
    config["repro_effective_switches"] = expand(job.variant)
    return config


def finished_epochs(checkpoint):
    """Number of finished epochs stored in a Lightning checkpoint (0 if there is none)."""
    if not checkpoint.exists():
        return 0
    import torch
    return int(torch.load(checkpoint, map_location="cpu", weights_only=False)["epoch"]) + 1


def celeba_needs_md5_skip(celeba_root):
    source = Path(celeba_root) / "celeba" / "SOURCE.json"
    return source.exists() and not json.loads(source.read_text()).get("md5_ok", False)


def job_env(job, where, run_dir, num_workers=None):
    env = os.environ.copy()
    env.update(ECBM_JOB_CONFIG=str(run_dir / "job_config.json"), ECBM_EXP_DIR=str(run_dir / "exp"),
               CUB_DATA_DIR=str(where["cub"]), CELEBA_DATA_DIR=str(where["celeba"]),
               CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUNBUFFERED="1")
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    if job.dataset == "celeba" and celeba_needs_md5_skip(where["celeba"]):
        env["CELEBA_SKIP_MD5"] = "1"
    if num_workers:
        env["ECBM_NUM_WORKERS"] = str(num_workers)
    return env


def export_weights(run_dir):
    """Network weights of last.ckpt without optimizer state (about half the size), for download to the Mac."""
    import torch
    checkpoint = torch.load(run_dir / "exp" / "last.ckpt", map_location="cpu", weights_only=False)
    weights = {k: v for k, v in checkpoint["state_dict"].items() if k.startswith("network.")}
    torch.save({"state_dict": weights, "epoch": checkpoint["epoch"]}, run_dir / "final_weights.pt")


def train(job, work, num_workers=None, log=print):
    where = paths(work)
    run_dir = where["runs"] / job.name
    exp_dir = run_dir / "exp"
    run_dir.mkdir(parents=True, exist_ok=True)
    phases = []
    for target in job.epochs:
        done = finished_epochs(exp_dir / "last.ckpt")
        if done >= target:
            log(f"{job.name}: {done} epochs already done (target {target})")
            continue
        config = job_config(job, target, exp_dir)
        (run_dir / "job_config.json").write_text(json.dumps(config, indent=2))
        env = job_env(job, where, run_dir, num_workers)
        command = [sys.executable, "compat_run.py", "main.py", "--dataset", job.dataset]
        log(f"{job.name}: epochs {done} -> {target} on GPU {env['CUDA_VISIBLE_DEVICES']}"
            + (f" (resume {config['resume_from_checkpoint']})" if config["resume_from_checkpoint"] else ""))
        started = time.time()
        with open(run_dir / "train.log", "a") as stream:
            stream.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(command)}\n"
                         f"===== job config: {json.dumps(config)}\n")
            stream.flush()
            code = subprocess.run(command, cwd=where["repo"], env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
        if code:
            raise RuntimeError(f"{job.name}: main.py exited with {code}; see {run_dir / 'train.log'}")
        reached = finished_epochs(exp_dir / "last.ckpt")
        if reached < target:
            raise RuntimeError(f"{job.name}: last.ckpt has {reached} epochs, expected {target}")
        phases.append({"from_epoch": done, "to_epoch": target, "minutes": (time.time() - started) / 60,
                       "resumed": config["resume_from_checkpoint"] is not None})
    export_weights(run_dir)
    summary = {"job": job.name, "dataset": job.dataset, "variant": job.variant, "seed": job.seed,
               "epochs": finished_epochs(exp_dir / "last.ckpt"), "phases": phases,
               "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    previous = run_dir / "train_done.json"
    if previous.exists():                       # keep the timings of earlier phases
        summary["phases"] = json.loads(previous.read_text()).get("phases", []) + phases
    previous.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job")
    parser.add_argument("--work", default=os.environ.get("WORK", "/workspace"))
    parser.add_argument("--num-workers", type=int, help="DataLoader workers (default: official 4 for CUB, 8 for CelebA)")
    parser.add_argument("--print-config", action="store_true", help="print the job config and exit")
    options = parser.parse_args()
    selected = jobs.get(options.job)
    if options.print_config:
        exp = paths(options.work)["runs"] / selected.name / "exp"
        print(json.dumps({e: job_config(selected, e, exp) for e in selected.epochs}, indent=2))
    else:
        print(json.dumps(train(selected, options.work, options.num_workers), indent=2))
