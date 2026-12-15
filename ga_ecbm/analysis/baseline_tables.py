"""CBM / CEM baselines and ECBM (keep-image) with wrong answers on CelebA (results/baselines/PLAN.md): tables and verdicts.

Usage: python -m ga_ecbm.analysis.baseline_tables [--split test] [--runs results/runs] [--noisy results/noise/runs]
                                                  [--baselines results/baselines/runs] [--out results/baselines]
Reads the scored runs (nothing is scored again) of the three CelebA seeds: GA-ECBM (posterior) and ECBM (official,
keep-image) without wrong answers from --runs, with wrong answers from --noisy, the CBM / CEM runs and ECBM
(keep-image) with wrong answers from --baselines. Writes baselines_<split>.md (tables, the verdicts of the plan, the
comparison with the values published in the ECBM paper) and baselines_<split>.json (every number).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ga_ecbm.analysis.noise_tables import fmt, holds, r3, summary
from ga_ecbm.pipeline.jobs import NOISE_RATES, SEEDS
from ga_ecbm.scoring.score import file_tag

RATES = (0.0,) + tuple(NOISE_RATES)
# key: (job kind in the run names, scoring variant, label)
MODELS = {"ga": ("ga", "posterior", "GA-ECBM"), "official": ("ecbm", "official", "ECBM (official)"),
          "keep_image": ("ecbm", "keep_image", "ECBM (keep-image)"), "cbm": ("cbm", "replace", "CBM"),
          "cem": ("cem", "replace", "CEM")}
METRICS = ("int_auc", "harm", "help", "net", "acc_full")
PLAIN = ("class_accuracy", "concept_accuracy", "concept_f1_macro", "overall_concept_accuracy")
# plan: GA-ECBM vs CBM / CEM: +0.020 intervention AUC and 1.0 point less harm; vs ECBM (keep-image) with wrong
# answers: +0.010 and 1.0 point, as in results/noise/PLAN.md
MARGIN_BASELINE_AUC, MARGIN_KEEP_AUC, MARGIN_HARM = 0.020, 0.010, 0.010
# ECBM paper (Xu et al., ICLR 2024), Table 1, CelebA, ResNet-101, five seeds: concept, overall concept, class accuracy
PUBLISHED = {"cbm": {"concept_accuracy": 0.837, "overall_concept_accuracy": 0.381, "class_accuracy": 0.246},
             "cem": {"concept_accuracy": 0.867, "overall_concept_accuracy": 0.457, "class_accuracy": 0.330}}
TOLERANCE = 0.03                                             # plan: within 3 points of the published value, or above


def load(folders, job, split, variant, rate):
    """Variant result of one run at one rate from the first folder that has a full scoring of it, or None."""
    tag = file_tag(split, rate)
    for folder in folders:
        for path in (folder / job / f"score_{tag}_{variant}.json", folder / job / f"score_{tag}.json"):
            if path.exists():
                report = json.loads(path.read_text())
                if report.get("limit") is None and variant in report.get("variants", {}):
                    return report["variants"][variant]
    return None


def collect(folders, split):
    """{model: {rate: {seed: summary + plain metrics}}} and {model: {rate: mean curve}}."""
    table, curves = {}, {}
    for key, (kind, variant, _) in MODELS.items():
        for rate in RATES:
            rows = []
            for seed in SEEDS:
                result = load(folders, f"cel_{kind}_s{seed}", split, variant, rate)
                if result is None:
                    continue
                values = summary(result) | {m: result["unintervened"][m] for m in PLAIN if m in result["unintervened"]}
                table.setdefault(key, {}).setdefault(rate, {})[seed] = values
                rows.append(result["curve"])
            if rows:
                curves.setdefault(key, {})[rate] = [
                    {"ratio": rows[0][i]["ratio"], "class_accuracy": float(np.mean([r[i]["class_accuracy"] for r in rows]))}
                    for i in range(len(rows[0]))]
    return table, curves


def gap(table, rate, a, b, metric):
    """Per-seed a - b of `metric` (seeds present for both)."""
    x, y = table.get(a, {}).get(rate, {}), table.get(b, {}).get(rate, {})
    return [x[s][metric] - y[s][metric] for s in SEEDS if s in x and s in y]


def verdicts(table):
    """GA-ECBM vs CBM and CEM at every rate; GA-ECBM vs ECBM (keep-image) at the rates > 0."""
    out = {}
    for other, margin, names, rates in (("cbm", MARGIN_BASELINE_AUC, ("NOT BETTER", "PARTLY", "BETTER"), RATES),
                                        ("cem", MARGIN_BASELINE_AUC, ("NOT BETTER", "PARTLY", "BETTER"), RATES),
                                        ("keep_image", MARGIN_KEEP_AUC, ("NOT KEPT", "PARTLY", "KEPT"), RATES[1:])):
        for rate in rates:
            auc, harm = gap(table, rate, "ga", other, "int_auc"), gap(table, rate, other, "ga", "harm")
            if len(auc) != len(SEEDS):
                continue
            entry = {"auc_gap": auc, "harm_gap": harm, "auc_criterion": bool(holds(auc, margin)),
                     "harm_criterion": bool(holds(harm, MARGIN_HARM)),
                     "other_higher_auc": bool(holds([-v for v in auc], margin)),
                     "other_less_harm": bool(holds([-v for v in harm], MARGIN_HARM))}
            entry["verdict"] = names[entry["auc_criterion"] + entry["harm_criterion"]]
            if other == "keep_image" and len(gap(table, 0.0, "ga", other, "int_auc")) == len(SEEDS):
                drop = {k: [table[k][0.0][s]["int_auc"] - table[k][rate][s]["int_auc"] for s in SEEDS]
                        for k in ("ga", "keep_image")}
                less = [k - g for k, g in zip(drop["keep_image"], drop["ga"])]
                entry["drop_gap"] = less
                entry["degradation"] = ("GA-ECBM degrades less" if holds(less, MARGIN_KEEP_AUC)
                                        else "ECBM (keep-image) degrades less" if holds([-v for v in less], MARGIN_KEEP_AUC)
                                        else "SIMILAR")
            out[f"{other}@{rate}"] = entry
    return out


def reproduction(table):
    """Our CBM / CEM without intervention against the ECBM paper: per metric our mean, the published value, and
    whether ours is within TOLERANCE below it or above."""
    out = {}
    for key, published in PUBLISHED.items():
        seeds = table.get(key, {}).get(0.0, {})
        if len(seeds) != len(SEEDS):
            continue
        out[key] = {m: {"ours": float(np.mean([v[m] for v in seeds.values()])), "published": p,
                        "comparable": bool(np.mean([v[m] for v in seeds.values()]) >= p - TOLERANCE)}
                    for m, p in published.items()}
    return out


def markdown(table, curves, verdict, repro, split):
    lines = [f"# CBM / CEM baselines and ECBM (keep-image) with wrong answers, CelebA, {split} split", "",
             "Plan and criteria: results/baselines/PLAN.md (written before these runs). ρ: share of the verified "
             "concepts answered wrongly (same draws as results/noise/PLAN.md). Mean ± SD over the seeds (ddof = 1); "
             "harm / help: images turned correct → wrong / wrong → correct, in %, averaged over the levels > 0.", "",
             "## Without intervention", "",
             "| Model | n | Class acc | Concept acc | Concept Macro F1 | Overall concept acc |", "|---|---|---|---|---|---|"]
    for key, (_, _, label) in MODELS.items():
        seeds = list(table.get(key, {}).get(0.0, {}).values())
        if seeds:
            lines.append(f"| {label} | {len(seeds)} | " + " | ".join(
                fmt([s[m] for s in seeds]) if all(m in s for s in seeds) else "–" for m in PLAIN) + " |")
    if repro:
        lines += ["", "Against the ECBM paper (Table 1, ResNet-101, five seeds; comparable = ours at most 3 points "
                  "below the published value, or above):", "",
                  "| Model | Metric | Ours | Published | Comparable |", "|---|---|---|---|---|"]
        for key, metrics in repro.items():
            for m, v in metrics.items():
                lines.append(f"| {MODELS[key][2]} | {m} | {r3(v['ours'])} | {r3(v['published'])} | "
                             f"{'yes' if v['comparable'] else 'no'} |")
    lines += ["", "## Interventions", "",
              "| Model | ρ | n | Int. AUC | Harm % | Help % | Help − harm % | Class acc, all verified |",
              "|---|---|---|---|---|---|---|---|"]
    for key, (_, _, label) in MODELS.items():
        for rate, by_seed in sorted(table.get(key, {}).items()):
            seeds = list(by_seed.values())
            lines.append(f"| {label} | {rate} | {len(seeds)} | " + " | ".join(
                fmt([s[m] for s in seeds], pct=m in ("harm", "help", "net")) for m in METRICS) + " |")
    lines += ["", "Per seed (Int. AUC / Harm %):", "",
              "| Model | ρ | " + " | ".join(f"seed {s}" for s in SEEDS) + " |", "|---|---|" + "---|" * len(SEEDS)]
    for key, (_, _, label) in MODELS.items():
        for rate, by_seed in sorted(table.get(key, {}).items()):
            lines.append(f"| {label} | {rate} | " + " | ".join(
                f"{r3(by_seed[s]['int_auc'])} / {r3(100 * by_seed[s]['harm'])}" if s in by_seed else "–"
                for s in SEEDS) + " |")
    lines += ["", "## Verdicts", ""]
    for name, v in verdict.items():
        other, rate = name.split("@")
        label = MODELS[other][2]
        text = (f"GA-ECBM vs {label}, ρ = {rate}: int. AUC GA-ECBM − {label} {fmt(v['auc_gap'])} (per seed "
                f"{', '.join(r3(x) for x in v['auc_gap'])}; criterion {'met' if v['auc_criterion'] else 'not met'}); "
                f"harm {label} − GA-ECBM {fmt(v['harm_gap'], pct=True)} points (per seed "
                f"{', '.join(r3(100 * x) for x in v['harm_gap'])}; criterion "
                f"{'met' if v['harm_criterion'] else 'not met'}) → **{v['verdict']}**.")
        if v["other_higher_auc"]:
            text += f" {label} has the higher int. AUC by the same margin."
        if v["other_less_harm"]:
            text += f" {label} has the lower harm by the same margin."
        if "degradation" in v:
            text += (f" Drop of int. AUC from ρ = 0, ECBM (keep-image) minus GA-ECBM: {fmt(v['drop_gap'])} → "
                     f"**{v['degradation']}**.")
        lines += [text, ""]
    if "ga" in curves:
        ratios = [row["ratio"] for row in curves["ga"][0.0]]
        lines += ["## Mean class accuracy per verified ratio", "",
                  "| Model | ρ | " + " | ".join(r3(r) for r in ratios) + " |", "|---|---|" + "---|" * len(ratios)]
        for key, (_, _, label) in MODELS.items():
            for rate, curve in sorted(curves.get(key, {}).items()):
                lines.append(f"| {label} | {rate} | " + " | ".join(r3(row["class_accuracy"]) for row in curve) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--runs", default="results/runs", help="runs of the paper, scored without wrong answers")
    parser.add_argument("--noisy", default="results/noise/runs", help="runs of the paper with wrong answers")
    parser.add_argument("--baselines", default="results/baselines/runs", help="CBM / CEM, ECBM keep-image with noise")
    parser.add_argument("--out", default="results/baselines")
    options = parser.parse_args()
    folders = [Path(options.runs), Path(options.noisy), Path(options.baselines)]
    table, curves = collect(folders, options.split)
    verdict, repro = verdicts(table), reproduction(table)
    out = Path(options.out)
    out.mkdir(parents=True, exist_ok=True)
    text = markdown(table, curves, verdict, repro, options.split)
    (out / f"baselines_{options.split}.md").write_text(text + "\n")
    (out / f"baselines_{options.split}.json").write_text(json.dumps(
        {"split": options.split, "rates": RATES, "verdicts": verdict, "reproduction": repro,
         "table": {k: {str(r): v for r, v in by.items()} for k, by in table.items()},
         "curves": {k: {str(r): v for r, v in by.items()} for k, by in curves.items()}}, indent=1))
    print(text)


if __name__ == "__main__":
    main()
