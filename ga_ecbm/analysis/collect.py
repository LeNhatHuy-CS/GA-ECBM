"""Collect the validation scores of all runs into one CSV and check the criteria fixed before the runs.

Usage: python -m ga_ecbm.analysis.collect [--runs results/runs] [--split val]
Writes <runs>/scores_<split>.csv (one row per run and scoring variant) and prints:
1. mean +- SD over seeds for every (dataset, model variant, scoring variant), with class and concept Macro F1
   (ga_ecbm.scoring.metrics; recomputed from the saved cases_<split>_<variant>.npz for score files without it);
2. reproduction gate for ECBM (official scoring) against the paper (arXiv 2401.14142, Table 1; the paper reports
   test numbers, so on validation this is only a signal);
3. GA-ECBM (posterior) vs ECBM (official) paired by seed, criteria fixed before the runs: intervention AUC +0.02;
   without intervention class drop <= 0.5 pt, concept drop <= 0.2 pt, overall concept drop <= 1 pt;
4. ECBM clean targets and the ablations (criteria fixed before the runs), when their runs are there:
   a. ECBM_clean_targets vs ECBM (official scoring, CUB, paired by seed): "better" if intervention AUC +0.01, overall
      concept +1 pt or class +0.5 pt (any one), which would justify seeds 123 / 2026;
   b. GA-ECBM vs ECBM_clean_targets with the criteria of 3;
   c. ablations, paired by seed (mean over the seeds both have), threshold 0.02 on the intervention AUC:
      gate (GA-ECBM vs GA_unit_gate), structure (GA_base_only vs ECBM), added losses (GA_unit_gate vs GA_base_only);
      a gain between 0.01 and 0.03 is flagged as close to the threshold (more seeds when fewer than 3).
Reads score_<split>.json and the per-variant files score_<split>_<variant>.json (scoring --separate).
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from ga_ecbm.scoring.metrics import from_cases

PAPER = {"cub": {"concept": 0.973, "overall": 0.713, "class": 0.812},
         "celeba": {"concept": 0.876, "overall": 0.478, "class": 0.343}}
REPRO_GATE = {"cub": {"concept": 0.971, "overall": 0.695, "class": 0.800}}   # paper mean - 2 SD
CELEBA_TOLERANCE = 0.02
CRITERIA = {"auc_gain": 0.02, "max_class_drop": 0.005, "max_concept_drop": 0.002, "max_overall_concept_drop": 0.01}
METRICS = ("class", "class_f1", "concept", "concept_f1", "overall", "int_auc", "harm_mean")


STAGE3_BETTER = {"int_auc": 0.01, "overall": 0.01, "class": 0.005}      # ECBM_clean_targets "better" than ECBM
ABLATION_GAIN = 0.02
CLOSE = (0.01, 0.03)                                                    # flagged as close to ABLATION_GAIN
# (name, model A, scoring A, model B, scoring B): A should beat B by ABLATION_GAIN in intervention AUC
ABLATIONS = [("gate", "ga", "posterior", "ga_unit_gate", "posterior"),
             ("structure", "ga_base_only", "posterior", "ecbm", "official"),
             ("added losses", "ga_unit_gate", "posterior", "ga_base_only", "posterior")]


def rows_from(runs, split):
    rows = []
    paths = sorted(Path(runs).glob(f"*/score_{split}.json")) + sorted(Path(runs).glob(f"*/score_{split}_*.json"))
    seen = set()
    for path in reversed(paths):                       # per-variant files (newer protocol) win over the merged file
        report = json.loads(path.read_text())
        if report.get("limit"):                       # smoke runs score a subset only
            continue
        if "variants" not in report:                  # stage summaries (<stage>_logs/score_<split>_summary.json)
            continue
        for name, result in report["variants"].items():
            if (report["job"], name) in seen:
                continue
            seen.add((report["job"], name))
            u = result["unintervened"]
            if "class_f1_macro" in u:                     # written by the current scoring
                class_f1, concept_f1 = u["class_f1_macro"], u["concept_f1_macro"]
            else:                                         # older scores: from the saved per-case predictions
                cases = path.parent / f"cases_{split}_{name}.npz"
                class_f1, concept_f1 = from_cases(cases) if cases.exists() else (float("nan"), float("nan"))
            harms = [row["harm_rate"] for row in result["curve"] if row["ratio"] > 0]
            rows.append({"job": report["job"], "dataset": report["dataset"], "variant": report["variant"],
                         "seed": report["seed"], "scoring": name, "epochs": report["checkpoint_epochs"],
                         "class": u["class_accuracy"], "class_f1": class_f1,
                         "concept": u["concept_accuracy"], "concept_f1": concept_f1,
                         "overall": u["overall_concept_accuracy"], "int_auc": result["intervention_auc"],
                         "harm_mean": float(np.mean(harms)) if harms else 0.0})
    return sorted(rows, key=lambda r: (r["job"], r["scoring"]))


def paired(rows, dataset, model_a, scoring_a, model_b, scoring_b):
    """Seeds both have, and the per-seed differences A - B of every metric."""
    a = {r["seed"]: r for r in rows if (r["dataset"], r["variant"], r["scoring"]) == (dataset, model_a, scoring_a)}
    b = {r["seed"]: r for r in rows if (r["dataset"], r["variant"], r["scoring"]) == (dataset, model_b, scoring_b)}
    seeds = sorted(set(a) & set(b))
    return seeds, {m: np.array([a[s][m] - b[s][m] for s in seeds]) for m in METRICS}


def main_criteria(diff):
    """Criteria of 3 on paired differences GA - baseline: list of the failed checks (empty = PASS)."""
    checks = {"auc_gain": diff["int_auc"].mean() >= CRITERIA["auc_gain"],
              "class": -diff["class"].mean() <= CRITERIA["max_class_drop"],
              "concept": -diff["concept"].mean() <= CRITERIA["max_concept_drop"],
              "overall": -diff["overall"].mean() <= CRITERIA["max_overall_concept_drop"]}
    return [k for k, v in checks.items() if not v]


def fmt(diff, metrics=("int_auc", "class", "concept", "overall", "harm_mean")):
    return " | ".join(f"d{m} {diff[m].mean():+.4f}" for m in metrics)


def ablations(rows, split):
    """Section 4 of the docstring; prints nothing for a part whose runs are not there yet."""
    print(f"\nECBM clean targets and ablations, {split}:")
    seeds, diff = paired(rows, "cub", "ecbm_clean_targets", "official", "ecbm", "official")
    if seeds:
        better = [m for m, gain in STAGE3_BETTER.items() if diff[m].mean() >= gain]
        print(f"  a. ECBM_clean_targets - ECBM (official), cub, seeds {seeds}: {fmt(diff)}")
        print(f"     -> {'BETTER (' + ', '.join(better) + '): worth seeds 123 / 2026' if better else 'not better: one-seed ablation only'}")
        for scoring in ("official", "keep_image"):
            s, d = paired(rows, "cub", "ga", "posterior", "ecbm_clean_targets", scoring)
            if s:
                failed = main_criteria(d)
                print(f"  b. GA-ECBM - ECBM_clean_targets ({scoring}), cub, seeds {s}: {fmt(d)} | "
                      f"{'PASS' if not failed else 'FAIL ' + str(failed)}")
    for dataset in sorted({r["dataset"] for r in rows}):
        for name, model_a, scoring_a, model_b, scoring_b in ABLATIONS:
            s, d = paired(rows, dataset, model_a, scoring_a, model_b, scoring_b)
            if not s:
                continue
            gain = d["int_auc"].mean()
            verdict = "PASS" if gain >= ABLATION_GAIN else "FAIL"
            if CLOSE[0] <= gain <= CLOSE[1]:          # more seeds only below 3
                verdict += " (close to the threshold" + (": more seeds)" if len(s) < 3 else ", 3 seeds: final)")
            print(f"  c. {name:12s} {dataset:6s} {model_a}/{scoring_a} - {model_b}/{scoring_b}, seeds {s}: "
                  f"{fmt(d)} | {verdict}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default=os.environ.get("RUNS", "results/runs"), help="one folder per run")
    parser.add_argument("--split", default="val")
    options = parser.parse_args()
    rows = rows_from(options.runs, options.split)
    if not rows:
        raise SystemExit(f"no score_{options.split}.json under {options.runs}")
    out = Path(options.runs) / f"scores_{options.split}.csv"
    with open(out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows -> {out}\n")

    groups = {}
    for row in rows:
        groups.setdefault((row["dataset"], row["variant"], row["scoring"]), []).append(row)
    print(f"{'dataset':7s} {'variant':20s} {'scoring':11s} seeds  " + "  ".join(f"{m:>15s}" for m in METRICS))
    for (dataset, variant, scoring), members in sorted(groups.items()):
        cells = []
        for m in METRICS:
            values = np.array([r[m] for r in members])
            cells.append(f"{values.mean():.4f}+-{values.std(ddof=1) if len(values) > 1 else 0:.4f}")
        print(f"{dataset:7s} {variant:20s} {scoring:11s} {len(members):5d}  " + "  ".join(f"{c:>15s}" for c in cells))

    print(f"\nReproduction gate (ECBM, official scoring, {options.split}; paper numbers are test):")
    for row in (r for r in rows if r["variant"] == "ecbm" and r["scoring"] == "official"):
        paper = PAPER[row["dataset"]]
        if row["dataset"] in REPRO_GATE:
            gate = REPRO_GATE[row["dataset"]]
            ok = all(row[m] >= gate[m] for m in gate)
            detail = ", ".join(f"{m} {row[m]:.4f} (>= {gate[m]})" for m in gate)
        else:
            ok = all(abs(row[m] - paper[m]) <= CELEBA_TOLERANCE for m in paper)
            detail = ", ".join(f"{m} {row[m]:.4f} (paper {paper[m]} +- {CELEBA_TOLERANCE})" for m in paper)
        print(f"  {row['job']:28s} {'PASS' if ok else 'FAIL'}  {detail}")

    print(f"\nGA-ECBM (posterior) vs ECBM (official), paired by seed, {options.split}:")
    for dataset in sorted({r["dataset"] for r in rows}):
        ecbm = {r["seed"]: r for r in rows if r["dataset"] == dataset and r["variant"] == "ecbm"
                and r["scoring"] == "official"}
        ga = {r["seed"]: r for r in rows if r["dataset"] == dataset and r["variant"] == "ga" and r["scoring"] == "posterior"}
        seeds = sorted(set(ecbm) & set(ga))
        if not seeds:
            continue
        diff = {m: np.array([ga[s][m] - ecbm[s][m] for s in seeds]) for m in ("int_auc", "class", "concept", "overall")}
        checks = {"auc_gain": diff["int_auc"].mean() >= CRITERIA["auc_gain"],
                  "class": -diff["class"].mean() <= CRITERIA["max_class_drop"],
                  "concept": -diff["concept"].mean() <= CRITERIA["max_concept_drop"],
                  "overall": -diff["overall"].mean() <= CRITERIA["max_overall_concept_drop"]}
        print(f"  {dataset}: seeds {seeds} | " + " | ".join(f"d{m} {v.mean():+.4f}" for m, v in diff.items())
              + f" | {'PASS' if all(checks.values()) else 'FAIL ' + str([k for k, v in checks.items() if not v])}")
    ablations(rows, options.split)


if __name__ == "__main__":
    main()
