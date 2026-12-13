"""Figures and paired bootstrap of the paper, from the test files already scored (no model is run).

Usage: python -m ga_ecbm.analysis.paper_figures [--runs results/runs] [--out paper/figures]
           [--numbers results/paper_numbers.json] [--lang vi]
Reads, for every run in --runs:
  <job>/score_test_<variant>.json   curves per verified ratio (mean over the subsets of a ratio) and the learned w(k)
  <job>/cases_test_<variant>.npz    per-image predictions for every verified subset (paired bootstrap)
  <job>/bench_speed.json            inference time per image (RTX 3090)
Writes curves.pdf, harm_help.pdf, ablation.pdf and speed_gate.pdf into --out and the numbers quoted in the text
(bootstrap intervals, ablation differences, speed, gate) into --numbers. --lang vi writes the same figures with
Vietnamese labels (the numbers file is then not written).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEDS = (42, 123, 2026)
SHORT = {"cub": "cub", "celeba": "cel"}
TITLE = {"cub": "CUB-200-2011", "celeba": "CelebA"}
# every text drawn in a figure, English / Vietnamese
TEXTS = {
    "official": ("ECBM (official)", "ECBM (gốc)"), "keep": ("ECBM (keep-image)", "ECBM (giữ ảnh)"),
    "groups_pct": ("Verified concept groups (%)", "Nhóm khái niệm đã xác minh (%)"),
    "concepts_pct": ("Verified concepts (%)", "Khái niệm đã xác minh (%)"),
    "class_acc": ("Class accuracy", "Độ chính xác lớp"),
    "harm": ("Harm: correct $\\to$ wrong (%)", "Gây hại: đúng $\\to$ sai (%)"),
    "help": ("Help: wrong $\\to$ correct (%)", "Sửa đúng: sai $\\to$ đúng (%)"),
    "gate": ("Gate", "Cổng"), "additive": ("Additive +\nexact inference", "Bảng cộng +\nsuy luận chính xác"),
    "losses": ("Added losses", "Loss bổ sung"), "threshold": (" threshold 0.02", " ngưỡng 0.02"),
    "d_auc": ("$\\Delta$ intervention AUC", "$\\Delta$ AUC can thiệp"),
    "k_groups": ("Verified groups $k$", "Số nhóm đã xác minh $k$"),
    "k_concepts": ("Verified concepts $k$", "Số khái niệm đã xác minh $k$"),
    "ms": ("ms per image (RTX 3090)", "ms mỗi ảnh (RTX 3090)"),
    "gate_title": ("Learned image weight $w(k)$", "Trọng số ảnh đã học $w(k)$"),
    "verified": ("Verified (%)", "Đã xác minh (%)"),
    "init": ("dotted: value at initialization", "chấm: giá trị lúc khởi tạo"),
}
# set by main(): runs folder, output folder, texts in the chosen language, models drawn
RUNS = OUT = None
TXT = {}
MODELS = []
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
B = 10000                                                      # bootstrap resamples

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED,
                     "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
                     "text.color": INK, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def job(dataset, variant, seed):
    return RUNS / f"{SHORT[dataset]}_{variant}_s{seed}"


def curve_file(dataset, variant, scoring, seed):
    return json.loads((job(dataset, variant, seed) / f"score_test_{scoring}.json").read_text())


def curve(dataset, variant, scoring, seed):
    return curve_file(dataset, variant, scoring, seed)["variants"][scoring]


def curves(dataset, variant, scoring, key):
    """[seeds, ratios] of one curve metric, and the ratios."""
    rows = [curve(dataset, variant, scoring, s)["curve"] for s in SEEDS]
    return np.array([[r[key] for r in c] for c in rows]), np.array([r["ratio"] for r in rows[0]])


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# ---------------------------------------------------------------- per-image decomposition (bootstrap)
def per_image(dataset, variant, scoring, seed):
    """Per-image intervention AUC and harm / help, whose means over the images are the reported values."""
    z = np.load(job(dataset, variant, seed) / f"cases_test_{scoring}.npz")
    labels, pred, ratios = z["labels"].astype(int), z["pred_y"].astype(int), z["ratios"]
    correct = pred == labels[None]                              # [subsets, images]
    base = correct[0]                                           # subset 0: nothing verified
    levels = np.unique(ratios)
    acc = np.stack([correct[ratios == r].mean(0) for r in levels])
    harm = np.stack([(base & ~correct[ratios == r]).mean(0) for r in levels[1:]]).mean(0)
    help_ = np.stack([(~base & correct[ratios == r]).mean(0) for r in levels[1:]]).mean(0)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    auc = trapezoid(acc, levels, axis=0) / (levels[-1] - levels[0])
    reported = curve(dataset, variant, scoring, seed)["intervention_auc"]
    assert abs(auc.mean() - reported) < 1e-6, (dataset, variant, scoring, seed, auc.mean(), reported)
    return {"auc": auc, "harm": harm, "help": help_}


def bootstrap(diff, rng):
    """95% percentile interval of the mean of per-image differences (images resampled, seeds kept together)."""
    n = len(diff)
    means = np.concatenate([diff[rng.integers(0, n, (1000, n))].mean(1) for _ in range(B // 1000)])
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), \
        float((means <= 0).mean())


def main(argv=None):
    global RUNS, OUT, TXT, MODELS
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default="results/runs", help="one folder per run")
    parser.add_argument("--out", default="paper/figures")
    parser.add_argument("--numbers", default="results/paper_numbers.json")
    parser.add_argument("--lang", default="en", choices=("en", "vi"))
    options = parser.parse_args(argv)
    vi = options.lang == "vi"
    RUNS, OUT = Path(options.runs), Path(options.out)
    TXT = {k: v[1] if vi else v[0] for k, v in TEXTS.items()}
    # (label, job variant, scoring variant, colour, line style, marker): colour follows the model in every figure
    MODELS = [("GA-ECBM", "ga", "posterior", "#257de0", "-", "o"),
              (TXT["official"], "ecbm", "official", "#f47230", "--", "s"),
              (TXT["keep"], "ecbm", "keep_image", "#00b894", ":", "^")]
    OUT.mkdir(parents=True, exist_ok=True)
    numbers = {}
    rng = np.random.default_rng(2024)

    # ---- paired bootstrap over test images: GA-ECBM - ECBM, mean over the three seeds per image
    numbers["bootstrap"] = {}
    for dataset in ("cub", "celeba"):
        ga = [per_image(dataset, "ga", "posterior", s) for s in SEEDS]
        for name, variant, scoring in (("official", "ecbm", "official"), ("keep_image", "ecbm", "keep_image")):
            other = [per_image(dataset, variant, scoring, s) for s in SEEDS]
            out = {}
            for metric in ("auc", "harm", "help"):
                diff = np.mean([g[metric] - o[metric] for g, o in zip(ga, other)], axis=0)
                scale = 100 if metric != "auc" else 1
                mean, lo, hi, p = bootstrap(diff * scale, rng)
                out[metric] = {"mean": mean, "ci95": [lo, hi], "share_of_resamples_le_0": p}
            numbers["bootstrap"][f"{dataset}_ga_vs_{name}"] = out

    # ---- Figure: intervention curves (class accuracy), mean +- SD over seeds
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.45))
    for ax, dataset in zip(axes, ("cub", "celeba")):
        for label, variant, scoring, colour, line, marker in MODELS:
            acc, ratios = curves(dataset, variant, scoring, "class_accuracy")
            mean, sd = acc.mean(0), acc.std(0, ddof=1)
            ax.fill_between(ratios * 100, mean - sd, mean + sd, color=colour, alpha=0.15, linewidth=0)
            ax.plot(ratios * 100, mean, line, color=colour, marker=marker, markersize=3.2, linewidth=1.4, label=label)
        ax.set_title(TITLE[dataset])
        ax.set_xlabel(TXT["groups_pct"] if dataset == "cub" else TXT["concepts_pct"])
        style(ax)
    axes[0].set_ylabel(TXT["class_acc"])
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "curves.pdf")
    plt.close(fig)

    # ---- Figure: harm and help per verified ratio
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.0), sharex="col")
    for col, dataset in enumerate(("cub", "celeba")):
        for row, (key, name) in enumerate((("harm_rate", TXT["harm"]), ("help_rate", TXT["help"]))):
            ax = axes[row, col]
            for label, variant, scoring, colour, line, marker in MODELS:
                values, ratios = curves(dataset, variant, scoring, key)
                mean, sd = values.mean(0) * 100, values.std(0, ddof=1) * 100
                keep = ratios > 0
                ax.fill_between(ratios[keep] * 100, (mean - sd)[keep], (mean + sd)[keep], color=colour, alpha=0.15,
                                linewidth=0)
                ax.plot(ratios[keep] * 100, mean[keep], line, color=colour, marker=marker, markersize=3.2,
                        linewidth=1.4, label=label)
            if row == 0:
                ax.set_title(TITLE[dataset])
            if col == 0:
                ax.set_ylabel(name)
            if row == 1:
                ax.set_xlabel(TXT["groups_pct"] if dataset == "cub" else TXT["concepts_pct"])
            style(ax)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.035))
    fig.tight_layout(h_pad=0.8, w_pad=1.5, rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "harm_help.pdf")
    plt.close(fig)

    # ---- Figure: ablations, paired by seed (difference in intervention AUC)
    parts = [(TXT["gate"], ("ga", "posterior"), ("ga_unit_gate", "posterior")),
             (TXT["additive"], ("ga_base_only", "posterior"), ("ecbm", "official")),
             (TXT["losses"], ("ga_unit_gate", "posterior"), ("ga_base_only", "posterior"))]
    numbers["ablation"] = {}
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.2), sharey=True)
    for ax, dataset in zip(axes, ("cub", "celeba")):
        means, sds, per_seed = [], [], []
        for name, (va, sa), (vb, sb) in parts:
            d = np.array([curve(dataset, va, sa, s)["intervention_auc"] - curve(dataset, vb, sb, s)["intervention_auc"]
                          for s in SEEDS])
            means.append(d.mean())
            sds.append(d.std(ddof=1))
            per_seed.append(d)
            numbers["ablation"][f"{dataset}:{name.replace(chr(10), ' ')}"] = {"mean": float(d.mean()),
                                                                            "sd": float(d.std(ddof=1)),
                                                                            "per_seed": d.round(4).tolist()}
        y = np.arange(len(parts))[::-1]
        ax.barh(y, means, height=0.55, color="#257de0", xerr=sds, error_kw={"elinewidth": 0.8, "ecolor": INK,
                                                                             "capsize": 2})
        for yi, d in zip(y, per_seed):
            ax.scatter(d, np.full(len(d), yi), s=7, color=INK, zorder=3, linewidths=0)
        span = max(abs(min(min(d) for d in per_seed)), max(max(d) for d in per_seed), 0.03)
        for yi, m, d, sd in zip(y, means, per_seed, sds):
            if m >= 0:
                ax.text(max(d.max(), m + sd) + 0.05 * span, yi, f"{m:+.3f}", fontsize=7, color=INK, va="center")
            else:
                ax.text(min(d.min(), m - sd) - 0.05 * span, yi, f"{m:+.3f}", fontsize=7, color=INK, va="center",
                        ha="right")
        ax.axvline(0.02, color=MUTED, linestyle="--", linewidth=0.8)
        ax.axvline(0, color=MUTED, linewidth=0.6)
        ax.text(0.02, y[0] + 0.45, TXT["threshold"], fontsize=6.5, color=MUTED, va="bottom")
        lo = min(min(d.min() for d in per_seed), 0)
        hi = max(max(d.max() for d in per_seed), 0.02)
        ax.set_xlim(lo - 0.62 * span, hi + 0.35 * span)
        ax.set_ylim(y[-1] - 0.5, y[0] + 0.85)
        ax.set_yticks(y, [p[0] for p in parts])
        ax.set_title(TITLE[dataset])
        ax.set_xlabel(TXT["d_auc"])
        style(ax)
        ax.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "ablation.pdf")
    plt.close(fig)

    # ---- Figure: inference time per image vs k (log scale) and learned gate w(k)
    numbers["speed"] = {}
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.15), gridspec_kw={"width_ratios": [1, 1, 1]})
    for ax, dataset in zip(axes[:2], ("cub", "celeba")):
        for label, variant, colour, line, marker in ((TXT["official"], "ecbm", "#f47230", "--", "s"),
                                                     ("GA-ECBM", "ga", "#257de0", "-", "o")):
            bench = json.loads((job(dataset, variant, 42) / "bench_speed.json").read_text())
            ks = [row["k"] for row in bench["per_k"]]
            ms = [row["ms_per_image"] for row in bench["per_k"]]
            numbers["speed"][f"{dataset}_{variant}"] = {"backbone_ms": bench["backbone_ms_per_image"],
                                                       "per_k": bench["per_k"]}
            ax.plot(ks, ms, line, color=colour, marker=marker, markersize=3.2, linewidth=1.4, label=label)
        backbone = numbers["speed"][f"{dataset}_ecbm"]["backbone_ms"]
        ax.axhline(backbone, color=MUTED, linestyle=":", linewidth=0.8)
        ax.text(ks[-1], backbone * 1.25, "backbone", fontsize=6.5, color=MUTED, ha="right")
        ax.set_yscale("log")
        ax.set_title(TITLE[dataset])
        ax.set_xlabel(TXT["k_groups"] if dataset == "cub" else TXT["k_concepts"])
        style(ax)
    axes[0].set_ylabel(TXT["ms"])
    axes[0].legend(frameon=False, loc="center right", fontsize=6.5)
    ax = axes[2]
    numbers["gate"] = {}
    init = {"cub": -3.1, "celeba": -1.4}
    for dataset, colour, marker in (("cub", "#257de0", "o"), ("celeba", "#257de0", "^")):
        gates = np.array([curve_file(dataset, "ga", "posterior", s)["gate"] for s in SEEDS], dtype=np.float32)
        k = np.arange(gates.shape[1])
        frac = k / k[-1] * 100
        start = np.exp(-k * np.log1p(np.exp(init[dataset])))
        numbers["gate"][dataset] = {"learned_mean": gates.mean(0).round(4).tolist(), "init": start.round(4).tolist()}
        ax.plot(frac, gates.mean(0), "-" if dataset == "cub" else "--", color=colour, marker=marker, markersize=2.6,
                linewidth=1.3, markevery=max(1, len(k) // 7))
        ax.plot(frac, start, ":", color=MUTED, linewidth=0.9)
        ax.text(frac[-1], gates.mean(0)[-1] - 0.1, TITLE[dataset].split("-")[0],
                fontsize=6.5, color=INK, ha="right")
    ax.text(2, 0.06, TXT["init"], fontsize=6.5, color=MUTED, ha="left")
    ax.set_ylim(0, 1.05)
    ax.set_title(TXT["gate_title"])
    ax.set_xlabel(TXT["verified"])
    style(ax)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "speed_gate.pdf")
    plt.close(fig)

    if not vi:
        Path(options.numbers).parent.mkdir(parents=True, exist_ok=True)
        Path(options.numbers).write_text(json.dumps(numbers, indent=2))
    print(json.dumps(numbers["bootstrap"], indent=1))
    print(json.dumps(numbers["ablation"], indent=1))
    print(json.dumps(numbers["gate"], indent=1))


if __name__ == "__main__":
    main()
