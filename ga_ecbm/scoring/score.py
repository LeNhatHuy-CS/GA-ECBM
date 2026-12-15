"""Score one trained job: accuracy without intervention and the paired intervention curve (validation by default).

Usage: python -m ga_ecbm.scoring.score JOB [--work /workspace] [--variants a,b] [--limit N] [--splits val] [--separate]
                                       [--noise RATE]
The test split is scored only with ALLOW_TEST_SCORING=1, set by hand once the test split is to be scored.
--noise RATE: the verifier answers a fraction RATE of the verified groups wrongly (protocol.noisy_answers); the
metrics are still computed against the annotations. Files get the tag <split>_noise<percent>, e.g.
score_test_noise10_official.json, so the scores without noise are never overwritten.

Scoring variants (inference only, same weights): ECBM "official" and "keep_image" (ecbm_inference.py), GA-ECBM
"posterior", "map" and "gate_off" (ga_inference.py), the CBM / CEM baselines "replace" (cbm_inference.py); protocol
and metrics: protocol.py, evaluate.py, metrics.py.
While a variant runs, a line "j/S subsets done ..., about M min left" is printed at most once a minute (ECBM on CUB
takes hours per variant).

Writes runs/<job>/score_<split>.json (merged with earlier variants) and runs/<job>/cases_<split>_<variant>.npz
(per case and subset: predicted label, p(true label), packed predicted concepts). GA-ECBM also writes
runs/<job>/energies_<split>.npz: E_class [N, C], E_concept [N, K, 2], theta, b_y, w(k) and the concept groups, from
which the posterior of every subset can be recomputed and split into image and per-concept terms.
"""
import argparse
import json
import os
import time

import numpy as np

from ga_ecbm.pipeline import jobs
from ga_ecbm.pipeline.workspace import checkpoint_of, paths
from ga_ecbm.scoring.cbm_inference import CBM_DECODERS, cbm_predictor
from ga_ecbm.scoring.ecbm_inference import ROUND2, ecbm_predictor
from ga_ecbm.scoring.evaluate import evaluate
from ga_ecbm.scoring.ga_inference import GA_DECODERS, ga_predictor
from ga_ecbm.scoring.loading import collect, eval_loaders, load_network, model_args, setup_official
from ga_ecbm.scoring.protocol import NOISE_SEED, group_index, intervention_plan, noisy_answers


def direct_energy_ecbm(model, features, labels, concepts, device):
    """Accuracy of the energies read directly (argmin), in chunks ([B, C, hid] is large)."""
    import torch
    pred_y, pred_c = [], []
    with torch.no_grad():
        for start in range(0, len(labels), 256):
            e_class, _, e_concept = model.energy_model(features[start:start + 256].to(device), None, True, use_cy=False)
            pred_y.append(e_class.argmin(1).cpu())
            pred_c.append(e_concept.argmin(2).cpu())
    return {"class_accuracy": float((torch.cat(pred_y) == labels).float().mean()),
            "concept_accuracy": float((torch.cat(pred_c) == concepts).float().mean())}


def save_energies(path, model, e_class, e_concept, labels, concepts, gate, groups, n_concepts):
    """energies_<split>.npz: per-case energies and the additive table. The GA-ECBM score splits into the image term, b_y
    and one term per concept, so single cases can be explained afterwards without running the network again."""
    np.savez_compressed(path, e_class=e_class.numpy().astype(np.float32),
                        e_concept=e_concept.numpy().astype(np.float32), labels=labels.numpy().astype(np.int16),
                        concepts=np.packbits(concepts.numpy().astype(np.uint8), axis=1), n_concepts=n_concepts,
                        theta=model.theta.detach().cpu().numpy().astype(np.float32),
                        label_bias=model.label_bias.detach().cpu().numpy().astype(np.float32),
                        gate=np.array(gate, dtype=np.float32),
                        groups=json.dumps([[int(i) for i in g] for g in groups]))


def save_cases(path, labels, concepts, n_concepts, plan, cases, **extra):
    """cases_<split>_<variant>.npz: per case and subset, predicted label, p(true label), packed predicted concepts
    (with noise also noise_wrong [N, G]: the (case, group) pairs answered wrongly)."""
    np.savez_compressed(path, labels=labels.numpy().astype(np.int16),
                        concepts=np.packbits(concepts.numpy().astype(np.uint8), axis=1),
                        n_concepts=n_concepts, ratios=np.array([r for r, _ in plan]),
                        subsets=json.dumps([g for _, g in plan]), **cases, **extra)


def file_tag(split, noise=0.0):
    """Split part of the output names: "test", or "test_noise10" for a verifier wrong on 10 % of the groups."""
    return f"{split}_noise{round(noise * 100):02d}" if noise else split


def score(job, work, splits=("val",), variants=None, limit=None, log=print, separate=False, noise=0.0):
    """Score `job` on each split; returns the last report.

    separate=False: every variant goes into runs/<job>/score_<split>.json (merged with the variants already there).
    separate=True:  each variant gets its own runs/<job>/score_<split>_<variant>.json, so that several processes can
                    score the variants of one job at the same time without writing the same file (score_stage).
    noise > 0: verified groups are answered wrongly at this rate (protocol.noisy_answers); output names get the tag
               <split>_noise<percent> and the energies are not saved again (they do not depend on the answers).
    """
    import torch
    if "test" in splits and os.environ.get("ALLOW_TEST_SCORING") != "1":
        raise SystemExit("test split: set ALLOW_TEST_SCORING=1, only once the test split is to be scored")
    where = paths(work)
    run_dir = where["runs"] / job.name
    checkpoint = checkpoint_of(run_dir)
    if not checkpoint.exists():
        raise SystemExit(f"{job.name}: no checkpoint in {run_dir}")
    variants = list(variants or job.variants_to_score)
    allowed = {"ga": GA_DECODERS, "cbm": CBM_DECODERS}.get(job.kind, ROUND2)
    unknown = [v for v in variants if v not in allowed]
    assert not unknown, f"{job.kind} variants are {sorted(allowed)}, got {unknown}"
    setup_official(work, job.dataset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args = model_args(where["repo"], job)
    model, epochs = load_network(job, checkpoint, args, device)
    from ga_ecbm.model import concept_groups
    groups = concept_groups(job.dataset, args.cpt_size)
    group_of = group_index(groups, args.cpt_size)
    plan = intervention_plan(job.dataset, len(groups))
    loaders = eval_loaders(job.dataset, where)
    for split in splits:
        started = time.time()
        inputs, labels, concepts = collect(model, loaders[split], job.dataset, job.kind, device, limit)
        tag = file_tag(split, noise)
        answers, extra = concepts, {}
        if noise:
            answers, wrong = noisy_answers(concepts, groups, noise)
            extra = {"noise_wrong": np.packbits(wrong.numpy(), axis=1)}
        out_file = run_dir / f"score_{tag}.json"
        report = json.loads(out_file.read_text()) if out_file.exists() and not separate else {}
        if report.get("checkpoint_epochs") not in (None, epochs) or report.get("n_cases") not in (None, len(labels)):
            report = {}                                        # older checkpoint or other limit: start again
        report.update({"job": job.name, "dataset": job.dataset, "variant": job.variant, "seed": job.seed,
                       "split": split, "checkpoint": checkpoint.name, "checkpoint_epochs": epochs,
                       "n_cases": len(labels), "limit": limit, "n_subsets": len(plan), "device": str(device)})
        if noise:
            report["noise"] = {"rate": noise, "seed": NOISE_SEED, "wrong_fraction": float(wrong.float().mean()),
                               "answer": "values of the group in another case whose values differ"}
        report.setdefault("variants", {})
        if job.kind == "ga":
            e_class, e_concept = inputs
            report["direct_energy"] = {"class_accuracy": float((e_class.argmin(1) == labels).float().mean()),
                                       "concept_accuracy": float((e_concept.argmin(2) == concepts).float().mean())}
            report["gate"] = model.gate(torch.arange(len(groups) + 1, device=device)).detach().cpu().tolist()
            if not noise:
                save_energies(run_dir / f"energies_{split}.npz", model, e_class, e_concept, labels, concepts,
                              report["gate"], groups, args.cpt_size)
        elif job.kind == "cbm":
            report["arch"] = model.arch
        else:
            report["direct_energy"] = direct_energy_ecbm(model, inputs[0], labels, concepts, device)
            first_round = []
            chunk = loaders[split].batch_size
            report["inference_chunk"] = chunk
        for name in variants:
            if job.kind == "ga":
                decode, use_gate = GA_DECODERS[name]
                predict = ga_predictor(model, inputs, answers, device, decode, use_gate)
            elif job.kind == "cbm":
                predict = cbm_predictor(model, inputs, answers, device)
            else:
                predict = ecbm_predictor(model.energy_model, inputs[0], answers, device, chunk, ROUND2[name],
                                         first_round)
            # the predictors read the answers; the metrics compare with the annotations
            result, cases = evaluate(predict, plan, group_of, labels, concepts,
                                     progress=lambda line, name=name: log(f"{job.name} {tag} {name}: {line}"))
            report["variants"][name] = result
            save_cases(run_dir / f"cases_{tag}_{name}.npz", labels, concepts, args.cpt_size, plan, cases, **extra)
            u = result["unintervened"]
            log(f"{job.name} {tag} {name}: class {u['class_accuracy']:.4f} | concept {u['concept_accuracy']:.4f} | "
                f"overall {u['overall_concept_accuracy']:.4f} | intervention AUC {result['intervention_auc']:.4f} | "
                f"{result['seconds'] / 60:.1f} min")
            report["minutes"] = (time.time() - started) / 60
            if separate:                                        # this variant only, in its own file
                single = {**report, "variants": {name: result}}
                (run_dir / f"score_{tag}_{name}.json").write_text(json.dumps(single, indent=2))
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


def scored_variant(job, work, split, variant, noise=0.0):
    """True if score_<split>_<variant>.json (separate=True) holds a full scoring (no case limit) of `variant`."""
    out_file = paths(work)["runs"] / job.name / f"score_{file_tag(split, noise)}_{variant}.json"
    if not out_file.exists():
        return False
    report = json.loads(out_file.read_text())
    return report.get("limit") is None and variant in report.get("variants", {})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job")
    parser.add_argument("--work", default=os.environ.get("WORK", "/workspace"))
    parser.add_argument("--variants", help="comma-separated; default: all variants of the model kind")
    parser.add_argument("--limit", type=int, help="score only the first N cases (default: the job's score_limit)")
    parser.add_argument("--splits", default="val", help="comma-separated: val, test (test needs ALLOW_TEST_SCORING=1)")
    parser.add_argument("--separate", action="store_true",
                        help="write each variant to score_<split>_<variant>.json (parallel scoring of one job)")
    parser.add_argument("--noise", type=float, default=0.0,
                        help="fraction of the verified groups answered wrongly (default 0: the annotations)")
    options = parser.parse_args()
    selected = jobs.get(options.job)
    score(selected, options.work, options.splits.split(","), options.variants and options.variants.split(","),
          options.limit if options.limit is not None else selected.score_limit, separate=options.separate,
          noise=options.noise)


if __name__ == "__main__":
    main()
