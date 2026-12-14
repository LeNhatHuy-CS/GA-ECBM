"""Fallible verifier (results/noise/PLAN.md): GA-ECBM and ECBM when a fraction of the verified groups is answered wrongly.

Usage: python -m ga_ecbm.analysis.noise_tables [--split test] [--base results/runs] [--noisy results/noise/runs]
                                               [--out results/noise] [--figure paper/figures/noise.pdf] [--lang vi]
Reads, for every run of the three seeds, the scoring without noise (rate 0: score_<split>_<variant>.json or the
merged score_<split>.json in --base) and with noise (score_<split>_noise<percent>_<variant>.json in --noisy); nothing
is scored again. Writes noise_<split>.md (tables and the verdicts of the plan) and noise_<split>.json (every number,
also the mean curves per verified ratio), and with --figure the figure of the paper: class accuracy, harm and help per
verified ratio, GA-ECBM and ECBM (official), one line style per rate (--lang vi: Vietnamese labels).
"""
import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

from ga_ecbm.pipeline.jobs import NOISE_RATES, SEEDS
from ga_ecbm.scoring.score import file_tag

DATASETS = {"cub": "CUB", "cel": "CelebA"}
MODELS = {"ecbm": ("ecbm", "official", "ECBM (official)"), "ga": ("ga", "posterior", "GA-ECBM"),
          "ga_w1": ("ga", "gate_off", "GA-ECBM, scored with w = 1")}
RATES = (0.0,) + tuple(NOISE_RATES)
METRICS = ("int_auc", "harm", "help", "net", "acc_full")
MARGIN_AUC, MARGIN_HARM = 0.010, 0.010                       # plan: +0.010 intervention AUC, 1.0 point of harm


def r3(x):
    return str(Decimal(repr(float(x))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def load(base, noisy, job, split, variant, rate):
    """(variant result, report) of one run at one rate, or (None, None)."""
    folder = (noisy if rate else base) / job
    tag = file_tag(split, rate)
    for path in (folder / f"score_{tag}_{variant}.json", folder / f"score_{tag}.json"):
        if path.exists():
            report = json.loads(path.read_text())
            if report.get("limit") is None and variant in report.get("variants", {}):
                return report["variants"][variant], report
    return None, None


def summary(result):
    after = [row for row in result["curve"] if row["ratio"] > 0]
    harm = float(np.mean([row["harm_rate"] for row in after]))
    help_ = float(np.mean([row["help_rate"] for row in after]))
    return {"int_auc": result["intervention_auc"], "harm": harm, "help": help_, "net": help_ - harm,
            "acc_full": result["curve"][-1]["class_accuracy"]}


def collect(base, noisy, split):
    """{dataset: {model: {rate: {seed: summary}}}}, mean curves and the realised share of wrong answers."""
    table, curves, wrong = {}, {}, {}
    for short in DATASETS:
        for key, (kind, variant, _) in MODELS.items():
            for rate in RATES:
                rows = []
                for seed in SEEDS:
                    result, report = load(base, noisy, f"{short}_{kind}_s{seed}", split, variant, rate)
                    if result is None:
                        continue
                    table.setdefault(short, {}).setdefault(key, {}).setdefault(rate, {})[seed] = summary(result)
                    rows.append(result["curve"])
                    if rate:
                        wrong.setdefault(short, {}).setdefault(rate, set()).add(round(report["noise"]["wrong_fraction"], 6))
                if rows:
                    curves.setdefault(short, {}).setdefault(key, {})[rate] = [
                        {"ratio": rows[0][i]["ratio"],
                         **{m: float(np.mean([r[i][m] for r in rows])) for m in ("class_accuracy", "harm_rate", "help_rate")}}
                        for i in range(len(rows[0]))]
    return table, curves, {s: {r: sorted(v) for r, v in by.items()} for s, by in wrong.items()}


def paired(table, short, rate, a, b, metric):
    """Per-seed differences a - b of `metric` (seeds present for both)."""
    x, y = table[short][a][rate], table[short][b][rate]
    return [x[s][metric] - y[s][metric] for s in SEEDS if s in x and s in y]


def drops(table, short, key, rate):
    """Per-seed intervention AUC at rate 0 minus at `rate`."""
    by = table[short][key]
    return [by[0.0][s]["int_auc"] - by[rate][s]["int_auc"] for s in SEEDS if s in by[0.0] and s in by[rate]]


def holds(values, margin):
    return len(values) == len(SEEDS) and np.mean(values) >= margin and all(v > 0 for v in values)


def verdicts(table):
    out = {}
    for short in table:
        for rate in RATES[1:]:
            if rate not in table[short].get("ga", {}) or rate not in table[short].get("ecbm", {}):
                continue
            auc = paired(table, short, rate, "ga", "ecbm", "int_auc")
            harm = paired(table, short, rate, "ecbm", "ga", "harm")
            kept = holds(auc, MARGIN_AUC) + holds(harm, MARGIN_HARM)
            less = [e - g for e, g in zip(drops(table, short, "ecbm", rate), drops(table, short, "ga", rate))]
            degrade = ("GA-ECBM degrades less" if holds(less, MARGIN_AUC)
                       else "ECBM degrades less" if holds([-v for v in less], MARGIN_AUC) else "SIMILAR")
            out[f"{short}@{rate}"] = {"auc_gap": auc, "harm_gap": harm, "drop_gap": less,
                                      "advantage": ["NOT KEPT", "PARTLY", "KEPT"][kept],
                                      "auc_criterion": bool(holds(auc, MARGIN_AUC)),
                                      "harm_criterion": bool(holds(harm, MARGIN_HARM)), "degradation": degrade}
    return out


def fmt(values, pct=False):
    values = [100 * v for v in values] if pct else values
    if len(values) == 1:
        return r3(values[0])
    return f"{r3(np.mean(values))} ± {r3(np.std(values, ddof=1))}"


def markdown(table, curves, wrong, verdict, split):
    lines = [f"# Fallible verifier, {split} split", "",
             "Plan and criteria: results/noise/PLAN.md (written before the noisy runs). Rate ρ: share of the verified "
             "groups answered wrongly; ρ = 0 is the scoring of the paper. Mean ± SD over the seeds (ddof = 1); harm / "
             "help: images turned correct → wrong / wrong → correct, in %, averaged over the levels > 0.", ""]
    for short, name in DATASETS.items():
        if short not in table:
            continue
        shares = ", ".join(f"ρ = {r}: {100 * v[0]:.2f} %" for r, v in sorted(wrong.get(short, {}).items()))
        lines += [f"## {name}", "", f"Realised share of wrong (image, group) pairs: {shares}.", "",
                  "| Model | ρ | n | Int. AUC | Harm % | Help % | Help − harm % | Class acc, all verified |",
                  "|---|---|---|---|---|---|---|---|"]
        for key, (_, _, label) in MODELS.items():
            for rate, by_seed in sorted(table[short].get(key, {}).items()):
                seeds = list(by_seed.values())
                lines.append(f"| {label} | {rate} | {len(seeds)} | " + " | ".join(
                    fmt([s[m] for s in seeds], pct=m in ("harm", "help", "net")) for m in METRICS) + " |")
        lines += ["", "Per seed (Int. AUC / Harm %):", "",
                  "| Model | ρ | " + " | ".join(f"seed {s}" for s in SEEDS) + " |", "|---|---|" + "---|" * len(SEEDS)]
        for key, (_, _, label) in MODELS.items():
            for rate, by_seed in sorted(table[short].get(key, {}).items()):
                lines.append(f"| {label} | {rate} | " + " | ".join(
                    f"{r3(by_seed[s]['int_auc'])} / {r3(100 * by_seed[s]['harm'])}" if s in by_seed else "–"
                    for s in SEEDS) + " |")
        lines.append("")
        for rate in RATES[1:]:
            v = verdict.get(f"{short}@{rate}")
            if not v:
                continue
            lines += [f"ρ = {rate}: GA-ECBM − ECBM int. AUC {fmt(v['auc_gap'])} (per seed "
                      f"{', '.join(r3(x) for x in v['auc_gap'])}; criterion {'met' if v['auc_criterion'] else 'not met'}); "
                      f"ECBM − GA-ECBM harm {fmt(v['harm_gap'], pct=True)} points (criterion "
                      f"{'met' if v['harm_criterion'] else 'not met'}) → **{v['advantage']}**. Drop of int. AUC from ρ = 0, "
                      f"ECBM minus GA-ECBM: {fmt(v['drop_gap'])} → **{v['degradation']}**.", ""]
        lines += ["Mean class accuracy per verified ratio (three seeds):", "",
                  "| Model | ρ | " + " | ".join(str(row["ratio"]) for row in curves[short]["ga"][0.0]) + " |",
                  "|---|---|" + "---|" * len(curves[short]["ga"][0.0])]
        for key, (_, _, label) in MODELS.items():
            for rate, curve in sorted(curves[short].get(key, {}).items()):
                lines.append(f"| {label} | {rate} | " + " | ".join(r3(row["class_accuracy"]) for row in curve) + " |")
        lines.append("")
    return "\n".join(lines)


def figure(curves, path, lang="en"):
    """3 x 2: class accuracy (top), harm (middle) and help (bottom) per verified ratio, CUB and CelebA; colour = model
    (as in the other figures of the paper), line style = rate of wrong answers; means over the three seeds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from ga_ecbm.analysis.paper_figures import MUTED, TEXTS, style      # also sets the rcParams of the paper
    text = {k: v[1] if lang == "vi" else v[0] for k, v in TEXTS.items()} | {"ga": "GA-ECBM"}
    models = [("ga", "#257de0", "o"), ("official", "#f47230", "s")]
    dashes = {0.0: "-", 0.1: "--", 0.2: ":"}
    fig, axes = plt.subplots(3, 2, figsize=(6.6, 5.6), sharex="col")
    for col, short in enumerate(DATASETS):
        for key, colour, marker in models:
            for rate, curve in sorted(curves[short]["ecbm" if key == "official" else key].items()):
                ratios = np.array([row["ratio"] for row in curve]) * 100
                acc = np.array([row["class_accuracy"] for row in curve])
                harm = np.array([row["harm_rate"] for row in curve]) * 100
                help_ = np.array([row["help_rate"] for row in curve]) * 100
                kw = dict(color=colour, linestyle=dashes[rate], marker=marker, markersize=2.6, linewidth=1.3)
                axes[0, col].plot(ratios, acc, **kw)
                axes[1, col].plot(ratios[1:], harm[1:], **kw)
                axes[2, col].plot(ratios[1:], help_[1:], **kw)
        axes[0, col].set_title({"cub": "CUB-200-2011", "cel": "CelebA"}[short])
        axes[2, col].set_xlabel(text["groups_pct"] if short == "cub" else text["concepts_pct"])
        for ax in axes[:, col]:
            style(ax)
    axes[0, 0].set_ylabel(text["class_acc"])
    axes[1, 0].set_ylabel(text["harm"])
    axes[2, 0].set_ylabel(text["help"])
    handles = [Line2D([], [], color=c, marker=m, markersize=3, linewidth=1.3, label=text[k]) for k, c, m in models]
    handles += [Line2D([], [], color=MUTED, linestyle=d, linewidth=1.3, label=f"$\\rho$ = {r:g}")
                for r, d in dashes.items()]
    fig.legend(handles=handles, frameon=False, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.025))
    fig.tight_layout(h_pad=0.8, w_pad=1.5, rect=(0, 0, 1, 0.978))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--base", default="results/runs", help="runs scored without noise (the paper)")
    parser.add_argument("--noisy", default="results/noise/runs", help="runs scored with noise")
    parser.add_argument("--out", default="results/noise")
    parser.add_argument("--figure", help="also draw the figure into this PDF (e.g. paper/figures/noise.pdf)")
    parser.add_argument("--lang", default="en", choices=("en", "vi"))
    options = parser.parse_args()
    table, curves, wrong = collect(Path(options.base), Path(options.noisy), options.split)
    verdict = verdicts(table)
    out = Path(options.out)
    out.mkdir(parents=True, exist_ok=True)
    text = markdown(table, curves, wrong, verdict, options.split)
    (out / f"noise_{options.split}.md").write_text(text + "\n")
    (out / f"noise_{options.split}.json").write_text(json.dumps(
        {"split": options.split, "rates": RATES, "wrong_share": wrong, "verdicts": verdict,
         "table": {s: {k: {str(r): v for r, v in by.items()} for k, by in m.items()} for s, m in table.items()},
         "curves": {s: {k: {str(r): v for r, v in by.items()} for k, by in m.items()} for s, m in curves.items()}},
        indent=1))
    if options.figure:
        figure(curves, options.figure, options.lang)
    print(text)


if __name__ == "__main__":
    main()
