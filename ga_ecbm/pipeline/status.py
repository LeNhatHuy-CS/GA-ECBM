"""Progress of every job under runs/: status, epochs done, seconds per epoch, last validation numbers.

Usage (on the instance, or locally after pulling): python -m ga_ecbm.pipeline.status [--work /workspace] [--epochs 300]
Seconds per epoch come from the wall times of the per-epoch TensorBoard scalars, so a stage-1 smoke job with two full
epochs gives the speed used for the estimates of ga_ecbm.pipeline.jobs.
"""
import argparse
import json
import os
from pathlib import Path


def tensorboard_series(exp_dir, tags):
    """{tag: [(wall_time, step, value)]} from every events file of a run."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    series = {tag: [] for tag in tags}
    for events in sorted(Path(exp_dir).rglob("events.out.tfevents.*")):
        accumulator = EventAccumulator(str(events), size_guidance={"scalars": 0})
        accumulator.Reload()
        for tag in tags:
            if tag in accumulator.Tags()["scalars"]:
                series[tag] += [(e.wall_time, e.step, e.value) for e in accumulator.Scalars(tag)]
    return {tag: sorted(points) for tag, points in series.items()}


def progress(run_dir, epochs_target):
    tags = ("epoch_val_loss", "accuracy_val_y_xy", "accuracy_val_y_post", "accuracy_val_c", "lr-SGD")
    series = tensorboard_series(run_dir / "exp", tags)
    val = series["epoch_val_loss"]
    row = {"epochs": len(val)}
    if len(val) >= 2:
        gaps = sorted(b[0] - a[0] for a, b in zip(val, val[1:]) if b[0] - a[0] < 3600)   # skip resume gaps
        if gaps:
            per_epoch = gaps[len(gaps) // 2]
            row.update(sec_per_epoch=round(per_epoch, 1), hours_300=round(per_epoch * epochs_target / 3600, 2))
    for tag, name in (("accuracy_val_y_xy", "val_y_xy"), ("accuracy_val_y_post", "val_y_post"),
                      ("accuracy_val_c", "val_c"), ("lr-SGD", "lr")):
        if series[tag]:
            row[name] = round(series[tag][-1][2], 4 if name != "lr" else 6)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", default=os.environ.get("WORK", "/workspace"))
    parser.add_argument("--epochs", type=int, default=300)
    options = parser.parse_args()
    runs = Path(options.work) / "runs"
    for run_dir in sorted(p for p in runs.iterdir() if p.is_dir()) if runs.exists() else []:
        state = json.loads((run_dir / "state.json").read_text()) if (run_dir / "state.json").exists() else {}
        row = {"status": state.get("status", "-"), "gpu": state.get("gpu")}
        if (run_dir / "exp").exists():
            row.update(progress(run_dir, options.epochs))
        if state.get("error"):
            row["error"] = state["error"]
        print(f"{run_dir.name:32s} " + " | ".join(f"{k} {v}" for k, v in row.items() if v is not None))


if __name__ == "__main__":
    main()
