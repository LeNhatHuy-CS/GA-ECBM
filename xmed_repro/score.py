"""Score one trained job: accuracy without intervention and the paired intervention curve (validation by default).

Usage: python score.py JOB [--work /workspace] [--variants a,b] [--limit N] [--splits val] [--separate]
The test split is scored only with ALLOW_TEST_SCORING=1, set by hand after the explicit approval for test scoring.

Both models are scored on the same cases and the same verified-concept subsets (protocol of the Kaggle score
notebooks, cub/notebooks/seed*/ga_ecbm_cub*_score_kaggle.ipynb, extended to CelebA):
- images: the official val/test loaders (CUB: CenterCrop 299, batch 64; CelebA: the official split, batch 512).
- subsets: CUB 28 concept groups, ratios 0, 0.1, ..., 1 with 5 random subsets per ratio (random.Random(2024), the same
  47 subsets as on Kaggle); CelebA 6 single concepts (official CelebA intervention is per concept), all 64 subsets.
  Verified concepts take their true value.
- ECBM (inference-only variants):
    official    copy of GradientInference.run_optim: Adam lr 0.1 on c_prob / y_prob, stop on the batch-mean E_class
                (EarlyStopping patience 10, delta 1), weights 1 : 1 : 0.01 (configs/*_inference.json); intervention
                round 2: verified logits (one-hot - 0.5) * 10, y reset, weights 0 : 0 : 3. The backbone runs once
                (same computation as the official script, which reruns it at every step); the chunks are the
                official batches (64 for CUB, 512 for CelebA), since the stopping rule uses the batch mean.
    keep_image  same round 1; round 2 keeps the image terms: weights 1 : 1 : 3.
- GA-ECBM (closed form, no optimisation):
    posterior   marginal p(y | x, c_S) and p(c_k | x, c_S), image weight w(k) learned;
    map         joint MAP decision over (y, c);
    gate_off    posterior with w(k) = 1 for every k.
- metrics: class accuracy and Macro F1, concept accuracy and Macro F1 (macro_f1.py), overall concept accuracy (all
  concepts right), accuracy of the unverified concepts, harm rate (right before, wrong after), help rate, intervention
  AUC (trapezoid of the mean class accuracy over the verified ratio, divided by the ratio range).
- progress: while a variant runs, a line "j/S subsets done ..., about M min left" at most once a minute (ECBM on CUB
  takes hours per variant; the speed of a shared GPU can be read after the first subsets).
Writes runs/<job>/score_<split>.json (merged with earlier variants) and runs/<job>/cases_<split>_<variant>.npz
(per case and subset: predicted label, p(true label), packed predicted concepts). GA-ECBM also writes
runs/<job>/energies_<split>.npz: E_class [N, C], E_concept [N, K, 2], theta, b_y, w(k) and the concept groups, from
which the posterior of every subset can be recomputed and split into image and per-concept terms.
"""
import argparse
import itertools
import json
import os
import random
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import jobs  # noqa: E402
from macro_f1 import class_f1_macro, concept_f1_macro  # noqa: E402
from repro_variants import expand  # noqa: E402
from run_job import celeba_needs_md5_skip, paths  # noqa: E402

CUB_RATIOS = [round(0.1 * i, 1) for i in range(11)]
CUB_REPEATS = 5
PLAN_SEED = 2024
ROUND1 = (1.0, 1.0, 0.01)                                     # lambda_xy, lambda_xc, lambda_cy of *_inference.json
ROUND2 = {"official": (0.0, 0.0, 3.0), "keep_image": (1.0, 1.0, 3.0)}
GA_DECODERS = {"posterior": ("posterior", True), "map": ("map", True), "gate_off": ("posterior", False)}
MAX_STEPS = 10000                                             # safety cap; the official loop has none
EVAL_BATCH = {"cub": 64, "celeba": None}                      # None: CelebA loaders use CELEBA_CONFIG (512)


def intervention_plan(dataset, n_groups):
    """[(ratio, sorted verified groups)], shared by every model of a dataset."""
    if dataset == "cub":
        rng = random.Random(PLAN_SEED)
        plan = []
        for ratio in CUB_RATIOS:
            count = int(round(ratio * n_groups))
            repeats = 1 if count in (0, n_groups) else CUB_REPEATS
            plan += [(ratio, sorted(rng.sample(range(n_groups), count))) for _ in range(repeats)]
        return plan
    return [(round(k / n_groups, 4), list(subset)) for k in range(n_groups + 1)
            for subset in itertools.combinations(range(n_groups), k)]


# ---------------------------------------------------------------- setup (official code on sys.path)
def import_official(work, dataset):
    where = paths(work)
    os.environ.setdefault("CUB_DATA_DIR", str(where["cub"]))
    os.environ.setdefault("CELEBA_DATA_DIR", str(where["celeba"]))
    if dataset == "celeba" and celeba_needs_md5_skip(where["celeba"]):
        os.environ["CELEBA_SKIP_MD5"] = "1"
    sys.path.insert(0, str(where["repo"]))
    from compat_run import apply_shims
    apply_shims()


def model_args(repo, job):
    """Model arguments as main.py builds them: configs/<dataset>.json + argparse defaults it does not contain."""
    config = json.loads((Path(repo) / "configs" / f"{job.dataset}.json").read_text())
    args = Namespace(**config)
    args.cy_perturb_prob = args.cy_permute_prob = 0.2         # main.py defaults (used in training only)
    args.freezebb = True
    for key, value in expand(job.variant).items():
        if key.startswith("ga_"):
            setattr(args, key, value)
    return args


def load_network(job, checkpoint, args, device):
    import torch
    from ga_ecbm_xmed import GAECBM
    from networks.EBM import ECBM
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    weights = {k[len("network."):]: v for k, v in state["state_dict"].items() if k.startswith("network.")}
    build = GAECBM if job.kind == "ga" else ECBM
    model = build(args, emb_size=args.emb_size, cpt_size=args.cpt_size, hid_size=args.hid_size, n_classes=args.n_classes)
    if job.kind == "ga":
        model.load_state_dict(weights)
    else:   # as ECBM.load_dict: c_prob / y_prob are inference variables, not weights
        weights = {k: v for k, v in weights.items() if "c_prob" not in k and "y_prob" not in k}
        missing, unexpected = model.load_state_dict(weights, strict=False)
        assert not unexpected and set(missing) <= {"energy_model.c_prob", "energy_model.y_prob"}, (missing, unexpected)
    return model.to(device).eval(), int(state.get("epoch", -1)) + 1


def eval_loaders(dataset, where):
    import data.data_util as data_util
    data_util.CUB_DATA_DIR, data_util.CELEBA_DATA_DIR = str(where["cub"]), str(where["celeba"])  # read at import
    _, val_loader, test_loader = data_util.get_dataset(Namespace(dataset=dataset, batch_size=EVAL_BATCH[dataset] or 64))
    return {"val": val_loader, "test": test_loader}


def collect(model, loader, dataset, kind, device, limit=None):
    """GA: (E_class, E_concept); ECBM: backbone features. Plus labels and concepts, for the first `limit` cases."""
    import torch
    from repro_litmodels import split_batch
    outputs, labels, concepts, seen = [], [], [], 0
    with torch.no_grad():
        for batch in loader:
            images, y, c = split_batch(batch, dataset)
            images = images.to(device)
            out = model.energies(images) if kind == "ga" else (model.backbone(images),)
            outputs.append(tuple(o.float().cpu() for o in out))
            labels.append(torch.as_tensor(y).long())
            concepts.append(torch.as_tensor(c).long())
            seen += len(images)
            if limit and seen >= limit:
                break
    cut = slice(0, limit)
    merged = tuple(torch.cat([o[i] for o in outputs])[cut] for i in range(len(outputs[0])))
    return merged, torch.cat(labels)[cut], torch.cat(concepts)[cut]


# ---------------------------------------------------------------- GA-ECBM
def ga_predictor(model, energies, concepts, device, decode, use_gate):
    import torch
    import torch.nn.functional as F
    e_class_all, e_concept_all = energies

    def predict(mask, k):
        probs_y, probs_c = [], []
        with torch.no_grad():
            for start in range(0, len(e_class_all), 256):
                part = slice(start, start + 256)
                e_class, e_concept = e_class_all[part].to(device), e_concept_all[part].to(device)
                m = v = weight = None
                if mask is not None:
                    m, v = mask[part].to(device), concepts[part].to(device)
                    counts = torch.full((len(e_class),), k, dtype=torch.long, device=device)
                    weight = model.gate(counts) if use_gate else torch.ones(len(e_class), device=device)
                if decode == "map":
                    y, c = model.map_decode(e_class, e_concept, m, v, weight)
                    probs_y.append(F.one_hot(y, e_class.shape[1]).float().cpu())
                    probs_c.append(c.float().cpu())
                else:
                    log_p_y, p_c = model.posterior(e_class, e_concept, m, v, weight)
                    probs_y.append(log_p_y.exp().cpu())
                    probs_c.append(p_c.cpu())
        return torch.cat(probs_y), torch.cat(probs_c), None
    return predict


# ---------------------------------------------------------------- ECBM (official gradient inference)
def author_run_optim(head, features, lambdas, concept_logits=None):
    """GradientInference.run_optim on precomputed backbone features (same loop, same stopping rule)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from utils import EarlyStopping
    count, device = len(features), features.device
    head.c_prob = nn.Parameter(torch.zeros(count, head.n_concepts, 2, device=device) if concept_logits is None
                               else concept_logits.clone())
    head.y_prob = nn.Parameter(torch.zeros(count, head.num_classes, 1, device=device))
    optimizer = torch.optim.Adam([{"params": [head.c_prob], "lr": 0.1}, {"params": [head.y_prob], "lr": 0.1}])
    stop = EarlyStopping(patience=10)
    lambda_xy, lambda_xc, lambda_cy = lambdas
    steps = 0
    with torch.enable_grad():
        while True:
            head.eval()
            optimizer.zero_grad()
            xy_en, cy_en, c_en, _ = head(features, None, False, use_cy=True)
            cpt_loss = sum(c_en[:, i, :].mean() for i in range(c_en.shape[1]))
            loss = lambda_xy * xy_en.mean() + lambda_xc * cpt_loss + lambda_cy * cy_en.mean()
            stop(xy_en.mean().detach(), None)
            loss.backward()
            optimizer.step()
            steps += 1
            if stop.early_stop or steps >= MAX_STEPS:
                break
    return (F.softmax(head.y_prob.detach(), dim=-2)[:, :, 0], F.softmax(head.c_prob.detach(), dim=-1)[:, :, 1],
            head.c_prob.detach().clone(), steps)


def ecbm_predictor(head, features, concepts, device, chunk, round2, first_round):
    """first_round: list shared by the variants of one run, filled by the call without intervention."""
    import torch
    import torch.nn.functional as F
    head.requires_grad_(False)

    def predict(mask, k):
        probs_y, probs_c, steps = [], [], []
        for b, start in enumerate(range(0, len(features), chunk)):
            x = features[start:start + chunk].to(device)
            if mask is None:
                if len(first_round) > b:                      # round 1 already run by an earlier variant
                    y, c, n = first_round[b]["y"], first_round[b]["c"], first_round[b]["steps"]
                else:
                    y, c, logits, n = author_run_optim(head, x, ROUND1)
                    first_round.append({"y": y, "c": c, "logits": logits, "steps": n})
            else:
                logits = first_round[b]["logits"].clone()
                m = mask[start:start + chunk].to(device)
                target = (F.one_hot(concepts[start:start + chunk].to(device), 2).float() - 0.5) * 10
                logits[m] = target[m]
                y, c, _, n = author_run_optim(head, x, round2, concept_logits=logits)
            probs_y.append(y.cpu())
            probs_c.append(c.cpu())
            steps.append(n)
        return torch.cat(probs_y), torch.cat(probs_c), steps
    return predict


# ---------------------------------------------------------------- shared evaluation
def summarize(probs_y, probs_c, labels, concepts, mask=None):
    pred_y = probs_y.argmax(1)
    pred_c = (probs_c > 0.5).long()
    correct_c = pred_c == concepts
    out = {"class_accuracy": float((pred_y == labels).float().mean()),
           "class_f1_macro": class_f1_macro(labels.numpy(), pred_y.numpy()),
           "concept_accuracy": float(correct_c.float().mean()),
           "concept_f1_macro": concept_f1_macro(concepts.numpy(), pred_c.numpy()),
           "overall_concept_accuracy": float(correct_c.all(1).float().mean())}
    if mask is not None and (~mask).any():
        out["unverified_concept_accuracy"] = float(correct_c[~mask].float().mean())
    return out, pred_y, pred_c


def evaluate(predict, plan, group_of, labels, concepts, progress=None, every=60.0):
    """Run `predict(mask, k)` on every subset of the plan; returns (result dict, per-case arrays).
    progress: called with a line "j/S subsets done ..." at most every `every` seconds."""
    import torch
    started = last = time.time()
    probs_y, probs_c, steps = predict(None, 0)
    base, base_pred, base_c = summarize(probs_y, probs_c, labels, concepts)
    base_correct = base_pred == labels
    rows, cases = [], {"pred_y": [], "p_true": [], "pred_c": []}
    all_steps = list(steps or [])
    for done, (ratio, groups) in enumerate(plan, 1):
        if progress and done > 1 and time.time() - last >= every:
            last = time.time()
            minutes = (last - started) / 60                       # round 1 + the first done - 1 subsets
            progress(f"{done - 1}/{len(plan)} subsets done after {minutes:.1f} min, "
                     f"about {minutes / (done - 1) * (len(plan) - done + 1):.0f} min left")
        if groups:
            mask = torch.isin(group_of, torch.tensor(groups)).expand(len(labels), -1)
            probs_y_i, probs_c_i, steps_i = predict(mask, len(groups))
            all_steps += list(steps_i or [])
            stats, pred, pred_c = summarize(probs_y_i, probs_c_i, labels, concepts, mask)
            stats["harm_rate"] = float((base_correct & (pred != labels)).float().mean())
            stats["help_rate"] = float((~base_correct & (pred == labels)).float().mean())
        else:
            probs_y_i, pred, pred_c = probs_y, base_pred, base_c
            stats = {**base, "harm_rate": 0.0, "help_rate": 0.0}
        rows.append({"ratio": ratio, "groups": groups, **stats})
        cases["pred_y"].append(pred.numpy().astype(np.int16))
        cases["p_true"].append(probs_y_i.gather(1, labels[:, None])[:, 0].numpy().astype(np.float16))
        cases["pred_c"].append(np.packbits(pred_c.numpy().astype(np.uint8), axis=1))
    by_ratio = {}
    for row in rows:
        by_ratio.setdefault(row["ratio"], []).append(row)
    keys = list(dict.fromkeys(k for row in rows for k in row if k not in ("ratio", "groups")))   # union, in order
    curve = [{"ratio": r, "subsets": len(group_rows),
              **{k: float(np.mean([row[k] for row in group_rows if k in row])) for k in keys
                 if any(k in row for row in group_rows)}}
             for r, group_rows in by_ratio.items()]
    ratios = [row["ratio"] for row in curve]
    integrate = getattr(np, "trapezoid", None) or np.trapz
    auc = float(integrate([row["class_accuracy"] for row in curve], ratios) / (ratios[-1] - ratios[0]))
    result = {"unintervened": base, "intervention_auc": auc, "curve": curve, "subsets": rows,
              "seconds": time.time() - started}
    if all_steps:
        result["inference_steps"] = {"min": int(min(all_steps)), "max": int(max(all_steps)),
                                     "mean": float(np.mean(all_steps)), "capped": int(sum(s >= MAX_STEPS for s in all_steps))}
    return result, {k: np.stack(v) for k, v in cases.items()}


def score(job, work, splits=("val",), variants=None, limit=None, log=print, separate=False):
    """Score `job` on each split; returns the last report.

    separate=False: every variant goes into runs/<job>/score_<split>.json (merged with the variants already there).
    separate=True:  each variant gets its own runs/<job>/score_<split>_<variant>.json, so that several processes can
                    score the variants of one job at the same time without writing the same file (score_stage.py).
    """
    import torch
    if "test" in splits and os.environ.get("ALLOW_TEST_SCORING") != "1":
        raise SystemExit("test split: set ALLOW_TEST_SCORING=1, only after the explicit approval for test scoring")
    where = paths(work)
    run_dir = where["runs"] / job.name
    checkpoint = run_dir / "exp" / "last.ckpt"
    if not checkpoint.exists():
        checkpoint = run_dir / "final_weights.pt"
    if not checkpoint.exists():
        raise SystemExit(f"{job.name}: no checkpoint in {run_dir}")
    variants = list(variants or job.variants_to_score)
    allowed = GA_DECODERS if job.kind == "ga" else ROUND2
    unknown = [v for v in variants if v not in allowed]
    assert not unknown, f"{job.kind} variants are {sorted(allowed)}, got {unknown}"
    import_official(work, job.dataset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args = model_args(where["repo"], job)
    model, epochs = load_network(job, checkpoint, args, device)
    from ga_ecbm_xmed import concept_groups
    groups = concept_groups(job.dataset, args.cpt_size)
    group_of = torch.zeros(args.cpt_size, dtype=torch.long)
    for g, indices in enumerate(groups):
        group_of[indices] = g
    plan = intervention_plan(job.dataset, len(groups))
    loaders = eval_loaders(job.dataset, where)
    for split in splits:
        started = time.time()
        inputs, labels, concepts = collect(model, loaders[split], job.dataset, job.kind, device, limit)
        out_file = run_dir / f"score_{split}.json"
        report = json.loads(out_file.read_text()) if out_file.exists() and not separate else {}
        if report.get("checkpoint_epochs") not in (None, epochs) or report.get("n_cases") not in (None, len(labels)):
            report = {}                                        # older checkpoint or other limit: start again
        report.update({"job": job.name, "dataset": job.dataset, "variant": job.variant, "seed": job.seed,
                       "split": split, "checkpoint": checkpoint.name, "checkpoint_epochs": epochs,
                       "n_cases": len(labels), "limit": limit, "n_subsets": len(plan), "device": str(device)})
        report.setdefault("variants", {})
        if job.kind == "ga":
            e_class, e_concept = inputs
            report["direct_energy"] = {"class_accuracy": float((e_class.argmin(1) == labels).float().mean()),
                                       "concept_accuracy": float((e_concept.argmin(2) == concepts).float().mean())}
            report["gate"] = model.gate(torch.arange(len(groups) + 1, device=device)).detach().cpu().tolist()
            # per-case energies and the additive table: the GA score splits into the image term, b_y and one term per
            # concept, so single cases can be explained afterwards without running the network again
            np.savez_compressed(run_dir / f"energies_{split}.npz", e_class=e_class.numpy().astype(np.float32),
                                e_concept=e_concept.numpy().astype(np.float32), labels=labels.numpy().astype(np.int16),
                                concepts=np.packbits(concepts.numpy().astype(np.uint8), axis=1), n_concepts=args.cpt_size,
                                theta=model.theta.detach().cpu().numpy().astype(np.float32),
                                label_bias=model.label_bias.detach().cpu().numpy().astype(np.float32),
                                gate=np.array(report["gate"], dtype=np.float32),
                                groups=json.dumps([[int(i) for i in g] for g in groups]))
        else:
            pred_y, pred_c = [], []
            with torch.no_grad():                              # energies read directly, in chunks ([B, C, hid] is large)
                for start in range(0, len(labels), 256):
                    e_class, _, e_concept = model.energy_model(inputs[0][start:start + 256].to(device), None, True,
                                                               use_cy=False)
                    pred_y.append(e_class.argmin(1).cpu())
                    pred_c.append(e_concept.argmin(2).cpu())
            report["direct_energy"] = {"class_accuracy": float((torch.cat(pred_y) == labels).float().mean()),
                                       "concept_accuracy": float((torch.cat(pred_c) == concepts).float().mean())}
            first_round = []
            chunk = loaders[split].batch_size
            report["inference_chunk"] = chunk
        for name in variants:
            if job.kind == "ga":
                decode, use_gate = GA_DECODERS[name]
                predict = ga_predictor(model, inputs, concepts, device, decode, use_gate)
            else:
                predict = ecbm_predictor(model.energy_model, inputs[0], concepts, device, chunk, ROUND2[name],
                                         first_round)
            result, cases = evaluate(predict, plan, group_of, labels, concepts,
                                     progress=lambda line, name=name: log(f"{job.name} {split} {name}: {line}"))
            report["variants"][name] = result
            np.savez_compressed(run_dir / f"cases_{split}_{name}.npz", labels=labels.numpy().astype(np.int16),
                                concepts=np.packbits(concepts.numpy().astype(np.uint8), axis=1),
                                n_concepts=args.cpt_size, ratios=np.array([r for r, _ in plan]),
                                subsets=json.dumps([g for _, g in plan]), **cases)
            u = result["unintervened"]
            log(f"{job.name} {split} {name}: class {u['class_accuracy']:.4f} | concept {u['concept_accuracy']:.4f} | "
                f"overall {u['overall_concept_accuracy']:.4f} | intervention AUC {result['intervention_auc']:.4f} | "
                f"{result['seconds'] / 60:.1f} min")
            report["minutes"] = (time.time() - started) / 60
            if separate:                                        # this variant only, in its own file
                single = {**report, "variants": {name: result}}
                (run_dir / f"score_{split}_{name}.json").write_text(json.dumps(single, indent=2))
            else:
                out_file.write_text(json.dumps(report, indent=2))   # after every variant: a crash keeps the others
    return report


def scored(job, work, split="val"):
    """True if every scoring variant of the job is in score_<split>.json for the current checkpoint."""
    out_file = paths(work)["runs"] / job.name / f"score_{split}.json"
    if not out_file.exists():
        return False
    report = json.loads(out_file.read_text())
    return (report.get("limit") == job.score_limit
            and all(v in report.get("variants", {}) for v in job.variants_to_score))


def scored_variant(job, work, split, variant):
    """True if score_<split>_<variant>.json (separate=True) holds a full scoring (no case limit) of `variant`."""
    out_file = paths(work)["runs"] / job.name / f"score_{split}_{variant}.json"
    if not out_file.exists():
        return False
    report = json.loads(out_file.read_text())
    return report.get("limit") is None and variant in report.get("variants", {})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job")
    parser.add_argument("--work", default=os.environ.get("WORK", "/workspace"))
    parser.add_argument("--variants", help="comma-separated; default: all variants of the model kind")
    parser.add_argument("--limit", type=int, help="score only the first N cases (default: the job's score_limit)")
    parser.add_argument("--splits", default="val", help="comma-separated: val, test (test needs ALLOW_TEST_SCORING=1)")
    parser.add_argument("--separate", action="store_true",
                        help="write each variant to score_<split>_<variant>.json (parallel scoring of one job)")
    options = parser.parse_args()
    selected = jobs.get(options.job)
    score(selected, options.work, options.splits.split(","), options.variants and options.variants.split(","),
          options.limit if options.limit is not None else selected.score_limit, separate=options.separate)
