"""Run a scoring-only stage on this instance: every task of jobs.score_tasks(STAGE), no training.

Usage: python -m ga_ecbm.pipeline.score_stage STAGE [--gpus 0,1,2,3] [--per-gpu N] [--work /workspace] [--dry-run]

- A task scores one or more variants of one trained job (scoring.score --separate: each variant writes its own
  runs/<job>/score_<split>_<variant>.json), or times it (bench_speed, validation images only).
- The weights must already be in runs/<job>/ (final_weights.pt; scripts/vast/push_runs.sh copies them up).
- Timing tasks (bench) run first, one at a time on the first GPU, while the instance is otherwise idle: a timing
  taken next to other processes would measure the sharing, not the model.
- Then the scoring tasks, longest first. --per-gpu N runs N tasks at the same time on each GPU: the ECBM gradient inference works on
  small batches and leaves most of a GPU idle, so several processes per GPU can finish sooner (check with nvidia-smi).
- Restartable: finished tasks are skipped. The test split needs ALLOW_TEST_SCORING=1 in the environment (set by hand,
  only once the test split is to be scored); scoring.score refuses otherwise.
Writes runs/score_<STAGE>.log, runs/score_<STAGE>_summary.json and the console output of every task in
runs/<job>/score_<STAGE>_<variants>.out (a progress line about once a minute); exit code 1 if a task failed.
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
from ga_ecbm.scoring.score import scored_variant


def done(task, work, split):
    """True if the task has already left its output files."""
    run_dir = paths(work)["runs"] / task.job.name
    if task.variants == ("bench",):
        return (run_dir / "bench_speed.json").exists()
    return all(scored_variant(task.job, work, split, v, task.noise) for v in task.variants)


def command(task, work, split):
    if task.variants == ("bench",):
        return [sys.executable, "-m", "ga_ecbm.pipeline.bench_speed", task.job.name, "--work", str(work)]
    return [sys.executable, "-m", "ga_ecbm.scoring.score", task.job.name, "--work", str(work), "--splits", split,
            "--variants", ",".join(task.variants), "--separate"] + (["--noise", str(task.noise)] if task.noise else [])


def out_file(runs, task, stage):
    """Console output of one task: runs/<job>/score_<stage>_<variants>[@noise<percent>].out. The two ECBM tasks of a
    job run at the same time, so each gets its own file; scripts/vast/status.sh shows the last line of each."""
    return runs / task.job.name / f"score_{stage}_{task.label}.out"


def lpt_slots(tasks, n_slots):
    """Longest first onto the least loaded slot: [(task, slot, start hour, end hour)], makespan."""
    free = [0.0] * n_slots
    plan = []
    for task in sorted(tasks, key=lambda t: -t.hours):
        slot = min(range(n_slots), key=free.__getitem__)
        plan.append((task, slot, free[slot], free[slot] + task.hours))
        free[slot] += task.hours
    return plan, max(free) if free else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=sorted(jobs.SCORE_STAGES))
    parser.add_argument("--gpus", help="comma-separated GPU indices (default: all)")
    parser.add_argument("--per-gpu", type=int, default=1, help="tasks run at the same time on each GPU")
    parser.add_argument("--work", default=os.environ.get("WORK", "/workspace"))
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    split = jobs.SCORE_STAGES[options.stage]["split"]
    tasks = jobs.score_tasks(options.stage)
    if options.gpus:
        gpus = [int(g) for g in options.gpus.split(",")]
    elif options.dry_run:
        gpus = list(range(jobs.STAGE_GPUS.get(options.stage, 4)))
    else:
        listed = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
        gpus = list(range(sum(line.startswith("GPU ") for line in listed.splitlines())))
        assert gpus, "no GPU visible (nvidia-smi -L)"
    benches = [t for t in tasks if t.variants == ("bench",)]           # timed alone, before any scoring
    scoring = [t for t in tasks if t.variants != ("bench",)]
    bench_hours = sum(t.hours for t in benches)
    slots = [gpu for gpu in gpus for _ in range(options.per_gpu)]       # slot -> GPU
    plan, makespan = lpt_slots(scoring, len(slots))
    makespan += bench_hours
    if options.dry_run:
        start = 0.0
        for task in benches:
            print(f"GPU {gpus[0]} alone:  {start:5.2f} h -> {start + task.hours:5.2f} h  {task.name}")
            start += task.hours
        for task, slot, start, end in plan:
            print(f"GPU {slots[slot]} slot {slot}: {bench_hours + start:5.2f} h -> {bench_hours + end:5.2f} h  "
                  f"{task.name}")
        print(f"scoring stage {options.stage} ({split}): {len(tasks)} tasks, {sum(t.hours for t in tasks):.1f} "
              f"GPU-hours, makespan {makespan:.1f} h with {options.per_gpu} per GPU on {len(gpus)} GPUs "
              f"(estimates assume no slowdown from sharing a GPU)")
        return

    work = Path(options.work)
    runs = paths(work)["runs"]
    missing = [t.job.name for t in tasks
               if not ((runs / t.job.name / "final_weights.pt").exists() or (runs / t.job.name / "exp/last.ckpt").exists())]
    assert not missing, f"no weights for {sorted(set(missing))}: run scripts/vast/push_runs.sh first"
    log_file = runs / f"score_{options.stage}.log"
    lock = threading.Lock()
    pending = [task for task, *_ in plan]                              # longest first
    results = {}

    def log(message):
        line = f"{time.strftime('%H:%M:%S')} {message}"
        with lock:
            print(line, flush=True)
            with open(log_file, "a") as stream:
                stream.write(line + "\n")

    def run(task, gpu):
        """Run one task on one GPU (skipped if its outputs exist) and record how it went."""
        if done(task, work, split):
            log(f"skip {task.name}: already scored")
            results[task.name] = {"status": "done", "minutes": 0}
            return
        started = time.time()
        log(f"GPU {gpu}: start {task.name}")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
        env["PYTHONPATH"] = os.pathsep.join(p for p in (str(PACKAGE_ROOT), env.get("PYTHONPATH")) if p)
        out = out_file(runs, task, options.stage)
        with open(out, "a") as stream:
            code = subprocess.run(command(task, work, split), env=env, stdout=stream,
                                  stderr=subprocess.STDOUT).returncode
        minutes = (time.time() - started) / 60
        ok = code == 0 and done(task, work, split)
        results[task.name] = {"status": "done" if ok else "failed", "minutes": round(minutes, 1),
                              "exit": code, "log": str(out)}
        log(f"GPU {gpu}: {'done' if ok else 'FAILED'} {task.name} in {minutes:.0f} min"
            + ("" if ok else f" (exit {code}); see {out}"))

    def worker(gpu):
        while True:
            with lock:
                if not pending:
                    return
                task = pending.pop(0)
            run(task, gpu)

    log(f"scoring stage {options.stage} ({split}): {len(tasks)} tasks, {options.per_gpu} per GPU on GPUs {gpus}, "
        f"estimated makespan {makespan:.1f} h")
    for task in benches:                                               # one at a time, nothing else running
        run(task, gpus[0])
    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in slots]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    (runs / f"score_{options.stage}_summary.json").write_text(json.dumps(results, indent=2))
    failed = [name for name, r in results.items() if r["status"] != "done"]
    log(f"scoring stage {options.stage} finished; failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
