"""Budget of the Vast.ai rentals: at most BUDGET USD in total (default 30). Local machine only, used by
scripts/vast/vast.sh; it reads ga_ecbm.pipeline.jobs for the estimates and changes nothing else.

  python budget.py check STAGE PRICE N_GPUS [CREDIT]        exit 1 if spent + estimate of the stage > budget, or if
                                                            the Vast credit is below the estimate (Vast stops the
                                                            instance when the credit runs out, mid-stage;
                                                            ALLOW_LOW_CREDIT=1 rents anyway). PER_GPU=N (scoring
                                                            stages): N tasks per GPU, and the estimate assumes that
                                                            they do not slow each other down, as measured on the test
                                                            stage (4 CUB ECBM tasks per RTX 3090)
  python budget.py open STAGE OFFER PRICE N_GPUS INSTANCE CREDIT   a rental starts (vast.sh create)
  python budget.py close INSTANCE CREDIT                    it ends (vast.sh destroy): hours x price, credit spent
  python budget.py show                                     every rental, total spent, what is left

Ledger: LEDGER, default ROOT/vast_runs/budget_ledger.json (ROOT: the folder that holds the repository). The cost of a rental is counted from create to
destroy at the offer price (a little above Vast's bill, which starts when the machine runs); when the credit could be
read before and after, the credit that was actually used is shown too.
"""
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ga_ecbm.pipeline import jobs  # noqa: E402

BUDGET = float(os.environ.get("BUDGET", 30))
LEDGER = Path(os.environ.get("LEDGER", REPO.parent / "vast_runs" / "budget_ledger.json"))


def load():
    return json.loads(LEDGER.read_text()) if LEDGER.exists() else []


def save(rows):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(rows, indent=2))


def makespan(stage, n_gpus, per_gpu=1):
    """Longest-first assignment, as run_stage.lpt_plan (per_gpu > 1: as score_stage.lpt_slots, assuming tasks that share
    a GPU do not slow each other down)."""
    free = [0.0] * (n_gpus * per_gpu)
    for hours in sorted(jobs.stage_hours(stage), reverse=True):     # training jobs or scoring tasks
        free[free.index(min(free))] += hours
    return max(free)


def cost(row, now=None):
    """Cost of a rental so far: open rentals count until now."""
    end = row.get("closed") or (now or time.time())
    return (end - row["opened"]) / 3600 * row["price"]


def spent(rows):
    return sum(cost(row) for row in rows)


def credit(value):
    try:
        return float(value)
    except ValueError:
        return None


def check(stage, price, n_gpus, credit_now=None):
    """Without PER_GPU the estimate is the upper one: one task per GPU at a time. With PER_GPU=N it is the time with N
    tasks per GPU, assuming no slowdown from the sharing, as measured on the test stage (check the progress lines in
    the first 30 min); the upper estimate is printed too."""
    rows = load()
    upper = makespan(stage, n_gpus) + jobs.SETUP_HOURS
    per_gpu = int(os.environ.get("PER_GPU", 1))
    hours = makespan(stage, n_gpus, per_gpu) + jobs.SETUP_HOURS
    estimate, already = hours * price, spent(rows)
    print(f"stage {stage}: about {hours:.1f} h x {price:.3f} USD/h = {estimate:.2f} USD (estimate, {per_gpu} task(s) "
          f"per GPU); spent so far {already:.2f}; budget {BUDGET:.2f} -> after this stage {BUDGET - already - estimate:.2f} left")
    if per_gpu > 1:
        print(f"  upper estimate, one task per GPU at a time: {upper:.1f} h = {upper * price:.2f} USD")
    if already + estimate > BUDGET:
        print("OVER BUDGET: not renting (cheaper offer, fewer jobs, or BUDGET=... after agreeing)")
        return 1
    if credit_now is not None and credit_now < estimate and os.environ.get("ALLOW_LOW_CREDIT") != "1":
        print(f"LOW CREDIT: {credit_now:.2f} USD on Vast < {estimate:.2f} USD estimated; Vast stops the instance when the "
              f"credit runs out, in the middle of the stage. Top up first (or ALLOW_LOW_CREDIT=1)")
        return 1
    return 0


def show():
    rows = load()
    now = time.time()
    print(f"{'stage':>5} {'instance':>10} {'USD/h':>6} {'hours':>6} {'cost':>6} {'credit used':>11}  state")
    for row in rows:
        hours = ((row.get("closed") or now) - row["opened"]) / 3600
        used = (f"{row['credit_before'] - row['credit_after']:.2f}"
                if row.get("credit_before") is not None and row.get("credit_after") is not None else "")
        print(f"{row['stage']:>5} {row['instance']:>10} {row['price']:>6.3f} {hours:>6.2f} {cost(row, now):>6.2f} "
              f"{used:>11}  {'destroyed' if row.get('closed') else 'RUNNING'}")
    total = spent(rows)
    print(f"spent {total:.2f} USD of {BUDGET:.2f}; left {BUDGET - total:.2f}")


def main(argv):
    command, args = argv[0], argv[1:]
    if command == "check":
        return check(args[0], float(args[1]), int(args[2]), credit(args[3]) if len(args) > 3 else None)
    if command == "open":
        stage, offer, price, n_gpus, instance, before = args
        rows = load()
        rows.append({"stage": stage, "offer": offer, "price": float(price), "n_gpus": int(n_gpus),
                     "instance": instance, "opened": time.time(), "credit_before": credit(before)})
        save(rows)
        return 0
    if command == "close":
        instance, after = args
        rows = load()
        for row in rows:
            if row["instance"] == instance and not row.get("closed"):
                row.update(closed=time.time(), credit_after=credit(after))
        save(rows)
        show()
        return 0
    if command == "show":
        show()
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
