"""Collect the validation scores of all runs into one CSV and check the criteria fixed before the runs.

Usage: python collect.py [--runs ~/Desktop/GA-ECBM/vast_runs] [--split val]
Writes <runs>/scores_<split>.csv (one row per run and scoring variant) and prints:
1. mean +- SD over seeds for every (dataset, model variant, scoring variant);
2. reproduction gate for ECBM (official scoring) against the paper (arXiv 2401.14142, Table 1; the paper reports
   test numbers, so on validation this is only a signal);
3. GA-ECBM (posterior) vs ECBM (official) paired by seed, criteria of plan.json: intervention AUC +0.02 or more;
   without intervention class drop <= 0.5 pt, concept drop <= 0.2 pt, overall concept drop <= 1 pt.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

PAPER = {"cub": {"concept": 0.973, "overall": 0.713, "class": 0.812},
         "celeba": {"concept": 0.876, "overall": 0.478, "class": 0.343}}
REPRO_GATE = {"cub": {"concept": 0.971, "overall": 0.695, "class": 0.800}}   # paper mean - 2 SD
CELEBA_TOLERANCE = 0.02
CRITERIA = {"auc_gain": 0.02, "max_class_drop": 0.005, "max_concept_drop": 0.002, "max_overall_concept_drop": 0.01}
METRICS = ("class", "concept", "overall", "int_auc", "harm_mean")


def rows_from(runs, split):
    rows = []
    for path in sorted(Path(runs).glob(f"*/score_{split}.json")):
        report = json.loads(path.read_text())
        if report.get("limit"):                       # smoke runs score a subset only
            continue
        for name, result in report["variants"].items():
            u = result["unintervened"]
            harms = [row["harm_rate"] for row in result["curve"] if row["ratio"] > 0]
            rows.append({"job": report["job"], "dataset": report["dataset"], "variant": report["variant"],
                         "seed": report["seed"], "scoring": name, "epochs": report["checkpoint_epochs"],
                         "class": u["class_accuracy"], "concept": u["concept_accuracy"],
                         "overall": u["overall_concept_accuracy"], "int_auc": result["intervention_auc"],
                         "harm_mean": float(np.mean(harms)) if harms else 0.0})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default=str(Path.home() / "Desktop/GA-ECBM/vast_runs"))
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


if __name__ == "__main__":
    main()
