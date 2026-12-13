"""Every test metric (three seeds) in one markdown file: summary table, every seed, intervention curve per level.

Usage: python -m ga_ecbm.analysis.result_tables [--runs results/runs] [--out results/test_tables.md]
Reads <job>/score_test_<variant>.json and <job>/bench_speed.json of every run; nothing is scored again.
"""
import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np


def r3(x):
    """Three decimals, rounded half up (0.0005 -> 0.001)."""
    return str(Decimal(repr(float(x))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))

TRAP = getattr(np, "trapezoid", None) or np.trapz              # as the intervention AUC, with Macro F1 for accuracy

RUNS = Path("results/runs")                                   # set by main()
NAME = {("ecbm", "official"): "ECBM (official)", ("ecbm", "keep_image"): "ECBM (keep-image)",
        ("ecbm_clean_targets", "official"): "ECBM clean targets (official)",
        ("ecbm_clean_targets", "keep_image"): "ECBM clean targets (keep-image)",
        ("ga", "posterior"): "GA-ECBM", ("ga", "map"): "GA-ECBM, joint MAP",
        ("ga", "gate_off"): "GA-ECBM, scored with w = 1",
        ("ga_unit_gate", "posterior"): "GA-ECBM w = 1", ("ga_unit_gate", "map"): "GA-ECBM w = 1, joint MAP",
        ("ga_unit_gate", "gate_off"): "GA-ECBM w = 1, scored with w = 1",
        ("ga_base_only", "posterior"): "Additive only", ("ga_base_only", "map"): "Additive only, joint MAP",
        ("ga_base_only", "gate_off"): "Additive only, scored with w = 1"}
ORDER = list(NAME)
CURVE = [("class_accuracy", "Class acc"), ("class_f1_macro", "Class F1"), ("concept_accuracy", "Concept acc"),
         ("concept_f1_macro", "Concept F1"), ("overall_concept_accuracy", "Overall"), ("harm_rate", "Harm %"),
         ("help_rate", "Help %")]


def load():
    out = {}
    for path in sorted(RUNS.glob("*/score_test_*.json")):
        report = json.loads(path.read_text())
        if "variants" not in report or report.get("limit"):
            continue
        for scoring, result in report["variants"].items():
            curve = result["curve"]
            u = result["unintervened"]
            row = {"seed": report["seed"], "class": u["class_accuracy"], "class_f1": u["class_f1_macro"],
                   "concept": u["concept_accuracy"], "concept_f1": u["concept_f1_macro"],
                   "overall": u["overall_concept_accuracy"], "int_auc": result["intervention_auc"],
                   "harm": float(np.mean([r["harm_rate"] for r in curve if r["ratio"] > 0])),
                   "help": float(np.mean([r["help_rate"] for r in curve if r["ratio"] > 0])),
                   "acc_full": curve[-1]["class_accuracy"], "curve": curve,
                   "auc_f1": float(TRAP([r["class_f1_macro"] for r in curve], [r["ratio"] for r in curve]))}
            out.setdefault((report["dataset"], report["variant"], scoring), []).append(row)
    return out


def fmt(values, pct=False):
    a = np.array(values) * (100 if pct else 1)
    if len(a) == 1:
        return r3(a[0])
    return f"{r3(a.mean())} ± {r3(a.std(ddof=1))}"


LOWER_IS_BETTER = {"harm"}                                     # every other column: higher is better


def bold_best(table, cols):
    """table: [(name, {column: [value per seed]})]. Bold the best cell of each column (compared on the rounded means;
    ties are all bold)."""
    shown = {}
    for col in cols:
        pct = col in ("harm", "help")
        means = [float(r3(np.mean(v[col]) * (100 if pct else 1))) for _, v in table]
        best = min(means) if col in LOWER_IS_BETTER else max(means)
        shown[col] = [f"**{fmt(v[col], pct)}**" if mean == best else fmt(v[col], pct)
                      for (_, v), mean in zip(table, means)]
    return [[shown[col][i] for col in cols] for i in range(len(table))]


def main(argv=None):
    global RUNS
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default="results/runs", help="one folder per run")
    parser.add_argument("--out", default="results/test_tables.md")
    options = parser.parse_args(argv)
    RUNS = Path(options.runs)
    data = load()
    lines = ["# Test results", "",
             "Source: `<run>/score_test_<scoring>.json`. Three seeds (42, 123, 2026), except ECBM clean targets (seed 42).",
             "Three decimals, rounded half up. CUB test: 5,794 images, 47 verified-group subsets; CelebA test: 3,376 images, 64 subsets. Mean ± SD (ddof = 1).",
             "Bold: best of each column in the summary table (highest; lowest for harm), compared on the rounded numbers.",
             "Harm / help: share of images turned correct → wrong / wrong → correct, averaged over the intervention levels > 0.",
             "\"Class acc, all verified\": class accuracy with every concept group verified.",
             "Intervention AUC by Macro F1: post hoc, not pre-specified; computed from the same scored curves.", ""]
    for ds, title in (("cub", "CUB"), ("celeba", "CelebA")):
        lines += [f"## {title}: summary", "",
                  "| Model / scoring | n | Class acc | Class Macro F1 | Concept acc | Concept Macro F1 | Overall | Int. AUC | Harm % | Help % | Class acc, all verified | Int. AUC by Macro F1 (post hoc) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        cols = ["class", "class_f1", "concept", "concept_f1", "overall", "int_auc", "harm", "help", "acc_full", "auc_f1"]
        table = [(key, {c: [r[c] for r in data[(ds, *key)]] for c in cols}) for key in ORDER if (ds, *key) in data]
        for (key, values), cells in zip(table, bold_best(table, cols)):
            lines.append(f"| {NAME[key]} | {len(values['class'])} | " + " | ".join(cells) + " |")
        lines += ["", f"## {title}: every seed", "",
                  "| Model / scoring | Seed | Class acc | Class F1 | Concept acc | Concept F1 | Overall | Int. AUC | Harm % | Help % | Int. AUC by F1 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for key in ORDER:
            for r in sorted(data.get((ds, *key), []), key=lambda r: r["seed"]):
                lines.append(f"| {NAME[key]} | {r['seed']} | {r3(r['class'])} | {r3(r['class_f1'])} | {r3(r['concept'])} | "
                             f"{r3(r['concept_f1'])} | {r3(r['overall'])} | {r3(r['int_auc'])} | {r3(100 * r['harm'])} | "
                             f"{r3(100 * r['help'])} | {r3(r['auc_f1'])} |")
        lines += ["", f"## {title}: intervention curve per verified ratio (mean over seeds)", ""]
        for key in ORDER:
            rows = data.get((ds, *key))
            if not rows:
                continue
            ratios = [c["ratio"] for c in rows[0]["curve"]]
            lines += [f"**{NAME[key]}** (n = {len(rows)})", "",
                      "| Metric | " + " | ".join(f"{x:.0%}" for x in ratios) + " |",
                      "|---|" + "---|" * len(ratios)]
            for field, label in CURVE:
                m = np.array([[c.get(field, np.nan) for c in r["curve"]] for r in rows]).mean(0)
                scale = 100 if field in ("harm_rate", "help_rate") else 1
                lines.append(f"| {label} | " + " | ".join(r3(v * scale) for v in m) + " |")
            lines.append("")
    # speed
    lines += ["## Inference time under intervention (RTX 3090, 256 images, ms per image, backbone apart)", "",
              "| Run | backbone | " + " | ".join(f"k={k}" for k in (0, 3, 7, 14, 21, 28)) + " |", "|---|---|" + "---|" * 6]
    for job in ("cub_ecbm_s42", "cub_ga_s42"):
        d = json.loads((RUNS / job / "bench_speed.json").read_text())
        per = {p["k"]: p for p in d["per_k"]}
        cells = [r3(per[k]['ms_per_image']) + (f" ({per[k]['steps_mean']:.0f} steps)" if "steps_mean" in per[k] else "")
                 for k in (0, 3, 7, 14, 21, 28)]
        lines.append(f"| {job} | {r3(d['backbone_ms_per_image'])} | " + " | ".join(cells) + " |")
    lines += ["", "| Run | backbone | " + " | ".join(f"k={k}" for k in range(7)) + " |", "|---|---|" + "---|" * 7]
    for job in ("cel_ecbm_s42", "cel_ga_s42"):
        d = json.loads((RUNS / job / "bench_speed.json").read_text())
        per = {p["k"]: p for p in d["per_k"]}
        cells = [r3(per[k]['ms_per_image']) + (f" ({per[k]['steps_mean']:.0f} steps)" if "steps_mean" in per[k] else "")
                 for k in range(7) if k in per]
        lines.append(f"| {job} | {r3(d['backbone_ms_per_image'])} | " + " | ".join(cells) + " |")
    lines += ["", "ECBM k > 0 is round 2 only; an intervention also needs round 1 (k = 0) once per image."]
    out = Path(options.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    main()
