"""Inference time per image of one trained job, without and with concept intervention (timing only, no metric).

Usage: python bench_speed.py JOB [--work /workspace] [--cases 256]

Runs on the first --cases validation images (the time does not depend on the split; no test image is used), with
the same code as score.py:
- backbone: ResNet-101 forward pass on one batch, the same for every model, reported apart;
- GA-ECBM: closed-form posterior (score.ga_predictor, learned gate) for k = 0 and for k verified concept groups;
- ECBM: official gradient inference (score.ecbm_predictor, "official" round 2); k = 0 is round 1, an intervention
  with k > 0 is round 2 started from round 1 (the time of round 1 is reported apart, since an intervention needs it).
k: CUB 0, 3, 7, 14, 21, 28 of 28 groups; CelebA 0 to 6 single concepts; one fixed random subset per k.
Writes runs/<job>/bench_speed.json.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import jobs  # noqa: E402
import score  # noqa: E402
from run_job import paths  # noqa: E402

K_VALUES = {"cub": (0, 3, 7, 14, 21, 28), "celeba": (0, 1, 2, 3, 4, 5, 6)}


def timed(fn, device):
    """Wall time of fn() in seconds, with the GPU queue drained before and after."""
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    out = fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - started, out


def bench(job, work, cases=256, log=print):
    import torch
    where = paths(work)
    run_dir = where["runs"] / job.name
    checkpoint = run_dir / "exp" / "last.ckpt"
    if not checkpoint.exists():
        checkpoint = run_dir / "final_weights.pt"
    score.import_official(work, job.dataset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args = score.model_args(where["repo"], job)
    model, _ = score.load_network(job, checkpoint, args, device)
    from ga_ecbm_xmed import concept_groups
    groups = concept_groups(job.dataset, args.cpt_size)
    group_of = torch.zeros(args.cpt_size, dtype=torch.long)
    for g, indices in enumerate(groups):
        group_of[indices] = g
    loader = score.eval_loaders(job.dataset, where)["val"]

    # backbone alone: one batch, after one warm-up pass
    from repro_litmodels import split_batch
    images = split_batch(next(iter(loader)), job.dataset)[0].to(device)
    with torch.no_grad():
        model.backbone(images)
        seconds, _ = timed(lambda: model.backbone(images), device)
    backbone_ms = 1000 * seconds / len(images)

    inputs, labels, concepts = score.collect(model, loader, job.dataset, job.kind, device, cases)
    n = len(labels)
    if job.kind == "ga":
        predict = score.ga_predictor(model, inputs, concepts, device, "posterior", True)
    else:
        first_round = []
        predict = score.ecbm_predictor(model.energy_model, inputs[0], concepts, device, loader.batch_size,
                                       score.ROUND2["official"], first_round)
    rng = random.Random(0)
    rows = []
    for k in K_VALUES[job.dataset]:
        if k > len(groups):
            continue
        mask = None
        if k:
            chosen = torch.tensor(sorted(rng.sample(range(len(groups)), k)))
            mask = torch.isin(group_of, chosen).expand(n, -1)
        seconds, (_, _, steps) = timed(lambda: predict(mask, k), device)
        row = {"k": k, "ms_per_image": 1000 * seconds / n}
        if steps:
            row["steps_mean"] = float(sum(steps) / len(steps))
        rows.append(row)
        log(f"{job.name} k={k}: {row['ms_per_image']:.3f} ms per image" +
            (f", {row['steps_mean']:.0f} optimisation steps" if steps else ""))
    report = {"job": job.name, "dataset": job.dataset, "kind": job.kind, "cases": n, "device": str(device),
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
              "backbone_ms_per_image": backbone_ms, "per_k": rows,
              "note": "ECBM k>0 is round 2 only; an intervention also needs round 1 (k=0) once per image"}
    (run_dir / "bench_speed.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job")
    parser.add_argument("--work", default=os.environ.get("WORK", "/workspace"))
    parser.add_argument("--cases", type=int, default=256, help="number of validation images timed")
    options = parser.parse_args()
    bench(jobs.get(options.job), options.work, options.cases)
