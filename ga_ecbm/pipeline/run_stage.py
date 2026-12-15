"""Run the jobs of one stage on all GPUs of the machine: train (run_job), then score on validation (scoring.score).

Usage:
  python -m ga_ecbm.pipeline.run_stage 2 [--gpus 0,1,2,3] [--work /workspace] [--num-workers N]
  python -m ga_ecbm.pipeline.run_stage 2 --dry-run [--price 0.855]   plan, projected makespan and cost (no GPU)

- Longest jobs first (LPT): with 4 GPUs the stage ends close to its longest job.
- One job per GPU at a time; each job is a separate process with CUDA_VISIBLE_DEVICES=<gpu>.
- Restartable: finished jobs are skipped, interrupted ones resume from exp/last.ckpt.
- A failed job is marked in runs/<job>/state.json and the GPU moves on to the next job.
- runs/stage<N>_summary.json and the printed table list status, minutes and the main validation numbers.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from ga_ecbm.official import PACKAGE_ROOT
from ga_ecbm.pipeline import jobs
from ga_ecbm.pipeline.workspace import paths
from ga_ecbm.scoring.score import scored


def lpt_plan(stage_jobs, n_gpus):
    """Longest-processing-time-first assignment: [(job, gpu index, start hour, end hour)], makespan."""
    free = [0.0] * n_gpus
    plan = []
    for job in sorted(stage_jobs, key=lambda j: -j.est_hours):
        gpu = min(range(n_gpus), key=free.__getitem__)
        plan.append((job, gpu, free[gpu], free[gpu] + job.est_hours))
        free[gpu] += job.est_hours
    return plan, max(free)


def write_state(run_dir, **values):
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "state.json"
    state = json.loads(path.read_text()) if path.exists() else {}
    state.update(values, updated=time.strftime("%Y-%m-%d %H:%M:%S"))
    path.write_text(json.dumps(state, indent=2))
    return state


def run_one(job, gpu, work, num_workers, log):
    run_dir = paths(work)["runs"] / job.name
    if scored(job, work):
        log(f"skip {job.name}: trained and scored")
        return write_state(run_dir, status="done")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(PACKAGE_ROOT), env.get("PYTHONPATH")) if p)
    started = time.time()
    write_state(run_dir, status="training", gpu=gpu, started=time.strftime("%Y-%m-%d %H:%M:%S"), error=None)
    steps = [("training", [sys.executable, "-m", "ga_ecbm.pipeline.run_job", job.name, "--work", str(work)]
              + (["--num-workers", str(num_workers)] if num_workers else []), run_dir / "run_job.out"),
             ("scoring", [sys.executable, "-m", "ga_ecbm.scoring.score", job.name, "--work", str(work)],
              run_dir / "score.out")]
    for status, command, out in steps:
        write_state(run_dir, status=status)
        log(f"GPU {gpu}: {status} {job.name}")
        with open(out, "a") as stream:
            code = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
        if code:
            log(f"GPU {gpu}: FAILED {status} {job.name} (exit {code}); see {out}")
            return write_state(run_dir, status="failed", error=f"{status} exit {code}, see {out.name}",
                               minutes=(time.time() - started) / 60)
    log(f"GPU {gpu}: done {job.name} in {(time.time() - started) / 60:.0f} min")
    return write_state(run_dir, status="done", minutes=(time.time() - started) / 60)


def headline(job, work):
    out_file = paths(work)["runs"] / job.name / "score_val.json"
    if not out_file.exists():
        return {}
    variants = json.loads(out_file.read_text()).get("variants", {})
    main = variants.get("official") or variants.get("posterior") or variants.get("replace") or {}
    if not main:
        return {}
    u = main["unintervened"]
    return {"class": round(u["class_accuracy"], 4), "concept": round(u["concept_accuracy"], 4),
            "overall": round(u["overall_concept_accuracy"], 4), "int_auc": round(main["intervention_auc"], 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=sorted(jobs.STAGES))
    parser.add_argument("--gpus", help="comma-separated GPU indices (default: all)")
    parser.add_argument("--work", default=os.environ.get("WORK", "/workspace"))
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--only", nargs="+", help="run only these jobs of the stage")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--price", type=float, default=0.855, help="instance price in USD per hour (dry run)")
    options = parser.parse_args()

    stage_jobs = [j for j in jobs.STAGES[options.stage] if not options.only or j.name in options.only]
    if options.gpus:
        gpus = [int(g) for g in options.gpus.split(",")]
    elif options.dry_run:
        gpus = [0, 1, 2, 3]
    else:                                                     # nvidia-smi: the parent process never touches CUDA
        listed = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
        gpus = list(range(sum(line.startswith("GPU ") for line in listed.splitlines())))
        assert gpus, "no GPU visible (nvidia-smi -L)"
    plan, makespan = lpt_plan(stage_jobs, len(gpus))
    if options.dry_run:
        for job, gpu, start, end in plan:
            print(f"GPU {gpus[gpu]}: {start:5.1f} h -> {end:5.1f} h  {job.name}")
        rented = makespan + jobs.SETUP_HOURS
        print(f"stage {options.stage}: {len(stage_jobs)} jobs, {sum(j.est_hours for j in stage_jobs):.1f} GPU-hours, "
              f"makespan {makespan:.1f} h on {len(gpus)} GPUs (+{jobs.SETUP_HOURS} h setup), about "
              f"{rented * options.price:.2f} USD at {options.price} USD/h (estimates; stage 1 measures the real speed)")
        return

    work = Path(options.work)
    paths(work)["runs"].mkdir(parents=True, exist_ok=True)
    log_file = paths(work)["runs"] / f"stage{options.stage}.log"
    lock = threading.Lock()
    pending = [job for job, *_ in plan]                       # LPT order

    def log(message):
        line = f"{time.strftime('%H:%M:%S')} {message}"
        with lock:
            print(line, flush=True)
            with open(log_file, "a") as stream:
                stream.write(line + "\n")

    def worker(gpu):
        while True:
            with lock:
                if not pending:
                    return
                job = pending.pop(0)
            try:
                run_one(job, gpu, work, options.num_workers, log)
            except Exception as error:                        # keep the GPU busy with the next job
                log(f"GPU {gpu}: error {job.name}: {error!r}")
                write_state(paths(work)["runs"] / job.name, status="failed", error=repr(error))

    log(f"stage {options.stage}: {len(stage_jobs)} jobs on GPUs {gpus}, estimated makespan {makespan:.1f} h")
    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    rows = []
    for job in stage_jobs:
        state_file = paths(work)["runs"] / job.name / "state.json"
        state = json.loads(state_file.read_text()) if state_file.exists() else {}
        rows.append({"job": job.name, "status": state.get("status"), "minutes": round(state.get("minutes") or 0),
                     "error": state.get("error"), **headline(job, work)})
    (paths(work)["runs"] / f"stage{options.stage}_summary.json").write_text(json.dumps(rows, indent=2))
    for row in rows:
        log(" | ".join(f"{k} {v}" for k, v in row.items() if v is not None))
    failed = [row["job"] for row in rows if row["status"] != "done"]
    log(f"stage {options.stage} finished; not done: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
