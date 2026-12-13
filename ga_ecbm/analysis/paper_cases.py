"""Qualitative figure of the paper: inference and explanation of single test cases of seed 42 (no model is run).

Usage: python -m ga_ecbm.analysis.paper_cases [--runs results/runs] [--bundle DIR] [--out paper/figures]
           [--json results/paper_cases.json] [--lang vi]
Reads <ga job>/cases_test_posterior.npz and <ecbm job>/cases_test_official.npz (predictions for every verified subset)
and <ga job>/energies_test.npz (E_class, E_concept, theta, b_y, w(k)); --bundle is the folder with the official clone
(ECBM/) and the data (data/raw/CUB_200_2011, data/CUB, data/celeba_root), for the CUB names and images and the CelebA
attribute list. Cases are picked by the fixed rule of ga_ecbm.analysis.qualitative (kinds A-D, fewest verified groups
first, largest change first), the same cases for both models. For every case the figure shows
  - the image and the true label,
  - the inference without intervention: GA-ECBM top-3 labels with probabilities, the ECBM label, and how many of
    the image's concepts each model predicts right; then the labels after the verification,
  - the exact split of the GA-ECBM log-odds between the true label and its rival (image term, the concept groups
    with the largest terms, the rest of the groups plus b_y), before and after the verification,
  - one sentence generated from the same numbers by a fixed template.
CelebA cases (kinds A and B) are written to the JSON only (the paper prints them as a text table, no face image).
Writes cases.pdf into --out and the case details into --json.
"""
import argparse
import collections
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from ga_ecbm.analysis.qualitative import GAScores, cub_names, load_cases, select     # same selection rule

SEED = 42
# set by main(): runs folder, bundle folder, outputs, language
RUNS = BUNDLE = OUT = JSON_OUT = None
VI = False

# ------------------------------------------------------------------ words drawn in the figure (English / Vietnamese)
TEXTS = {
    "before": ("Without intervention", "Chưa can thiệp"),
    "after": ("After verifying {k} group{s}", "Sau khi xác minh {k} nhóm"),
    "concepts_right": ("concepts right: GA {g}, ECBM {e} (of {n})", "khái niệm đúng: GA {g}, ECBM {e} (/{n})"),
    "image": ("image term", "số hạng ảnh"),
    "rest": ("other {n} groups + $b_y$", "{n} nhóm còn lại + $b_y$"),
    "bar_before": ("without intervention", "chưa can thiệp"),
    "bar_after": ("after verification", "sau khi xác minh"),
    "axis": ("log-odds term (> 0 favours the true label)", "đóng góp log-odds (> 0: nghiêng về nhãn đúng)"),
    "total": ("total {x} → {y}", "tổng {x} → {y}"),
    "gt": ("true label:\n{y}", "nhãn đúng:\n{y}"),
    "ecbm": ("ECBM", "ECBM (gốc)"),
    "kind": ({"A": "(A) ECBM right → wrong", "B": "(B) GA-ECBM wrong → right", "C": "(C) GA-ECBM right → wrong",
              "D": "(D) GA-ECBM wrong with all 28 groups verified"},
             {"A": "(A) ECBM đúng → sai", "B": "(B) GA-ECBM sai → đúng", "C": "(C) GA-ECBM đúng → sai",
              "D": "(D) GA-ECBM sai dù xác minh cả 28 nhóm"}),
    "none": ("none", "không có"), "not": ("not {v}", "không {v}"),
    "verified_mark": (" ✓", " ✓"),
}
TXT = {}                                                      # TEXTS in the chosen language

GROUP_VI = {"bill_shape": "dáng mỏ", "wing_color": "màu cánh", "upperparts_color": "màu phần trên",
            "underparts_color": "màu phần dưới", "breast_pattern": "hoa văn ngực", "back_color": "màu lưng",
            "tail_shape": "dáng đuôi", "upper_tail_color": "màu đuôi trên", "head_pattern": "hoa văn đầu",
            "breast_color": "màu ngực", "throat_color": "màu họng", "eye_color": "màu mắt",
            "bill_length": "độ dài mỏ", "forehead_color": "màu trán", "under_tail_color": "màu đuôi dưới",
            "nape_color": "màu gáy", "belly_color": "màu bụng", "wing_shape": "dáng cánh", "size": "kích thước",
            "shape": "dáng", "back_pattern": "hoa văn lưng", "tail_pattern": "hoa văn đuôi",
            "belly_pattern": "hoa văn bụng", "primary_color": "màu chính", "leg_color": "màu chân",
            "bill_color": "màu mỏ", "crown_color": "màu đỉnh đầu", "wing_pattern": "hoa văn cánh"}
VALUE = {  # CUB value -> (English, Vietnamese)
    "brown": ("brown", "nâu"), "grey": ("grey", "xám"), "yellow": ("yellow", "vàng"), "black": ("black", "đen"),
    "white": ("white", "trắng"), "buff": ("buff", "vàng da bò"), "blue": ("blue", "xanh dương"),
    "solid": ("solid", "trơn"), "striped": ("striped", "sọc"), "multi-colored": ("multi-coloured", "nhiều màu"),
    "spotted": ("spotted", "đốm"), "notched_tail": ("notched", "chẻ"), "eyebrow": ("eyebrow", "có mày"),
    "plain": ("plain", "trơn"), "dagger": ("dagger", "dao găm"), "hooked_seabird": ("hooked (seabird)", "móc (chim biển)"),
    "all-purpose": ("all-purpose", "đa dụng"), "cone": ("cone", "hình nón"),
    "about_the_same_as_head": ("as long as head", "dài bằng đầu"), "shorter_than_head": ("shorter than head", "ngắn hơn đầu"),
    "rounded-wings": ("rounded", "tròn"), "pointed-wings": ("pointed", "nhọn"),
    "small_(5_-_9_in)": ("small", "nhỏ"), "medium_(9_-_16_in)": ("medium", "vừa"),
    "very_small_(3_-_5_in)": ("very small", "rất nhỏ"), "duck-like": ("duck-like", "giống vịt"),
    "perching-like": ("perching", "chim đậu cành")}
SPECIES_FIX = {"Forsters Tern": "Forster's Tern", "White crowned Sparrow": "White-crowned Sparrow",
               "White throated Sparrow": "White-throated Sparrow", "Black throated Sparrow": "Black-throated Sparrow",
               "Chestnut sided Warbler": "Chestnut-sided Warbler", "Black and white Warbler": "Black-and-white Warbler",
               "Bay breasted Warbler": "Bay-breasted Warbler", "Black throated Blue Warbler": "Black-throated Blue Warbler",
               "Green tailed Towhee": "Green-tailed Towhee", "Glaucous winged Gull": "Glaucous-winged Gull",
               "Artic Tern": "Arctic Tern", "Brandt Cormorant": "Brandt's Cormorant",
               "Red breasted Merganser": "Red-breasted Merganser"}
CELEBA_VISIBLE = ["Attractive", "High_Cheekbones", "Male", "Mouth_Slightly_Open", "Smiling", "Wearing_Lipstick"]
CELEBA_HIDDEN = ["Heavy_Makeup", "Wavy_Hair"]

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, BLUE_LIGHT = "#257de0", "#a9cdf5"                       # GA-ECBM after / before (one hue, light -> dark)
plt.rcParams.update({"font.family": ["DejaVu Serif", "DejaVu Sans"], "font.size": 7, "axes.edgecolor": MUTED,
                     "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": INK, "xtick.labelsize": 6.3,
                     "ytick.labelsize": 6.5, "text.color": INK, "pdf.fonttype": 42, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.02})


def signed(x):
    """+1.23 / −1.23 with a true minus sign."""
    return f"{x:+.2f}".replace("-", "\u2212")


def species(name):
    return SPECIES_FIX.get(name, name)


def short(name):
    """Species name shortened for the narrow text column (Magnolia Warbler -> Magnolia W.)."""
    words = name.split()
    return " ".join(words[:-1] + [words[-1][0] + "."]) if len(words) > 1 and len(name) > 16 else name


def group_label(concepts, group):
    raw = concepts[group[0]].split("::")[0].removeprefix("has_")
    return GROUP_VI.get(raw, raw) if VI else raw.replace("_", " ")


def group_value(concepts, group, values):
    """Readable value of a CUB group: the active values; one-concept groups say 'not <value>' when absent."""
    names = [concepts[k].split("::", 1)[1] for k in group]
    word = [VALUE.get(n, (n.replace("_", " "),) * 2)[1 if VI else 0] for n in names]
    if len(group) == 1:
        return word[0] if values[group[0]] else TXT["not"].format(v=word[0])
    on = [w for w, k in zip(word, group) if values[k]]
    return "/".join(on) if on else TXT["none"]


class Grouped:
    """x[i, g] -> the concepts of group g of case i (the view qualitative.select expects)."""
    def __init__(self, array, groups):
        self.array, self.groups = array, groups

    def __getitem__(self, item):
        i, g = item
        return self.array[i][self.groups[g]]


def pick(prefix, groups, per_kind=1):
    ga = load_cases(RUNS / f"{prefix}_ga_s{SEED}" / "cases_test_posterior.npz")
    ecbm = load_cases(RUNS / f"{prefix}_ecbm_s{SEED}" / "cases_test_official.npz")
    view = lambda z: dict(z, concepts=Grouped(z["concepts"], groups), pred_c=[Grouped(p, groups) for p in z["pred_c"]])
    picked, counts = select(view(ga), view(ecbm), per_kind, Grouped(ecbm["pred_c"][0], groups))
    return ga, ecbm, picked, counts


def rival_of(i, j, y, ga, ecbm, probs_after):
    """The label the true label is compared with: the first wrong one of GA after, GA before, ECBM after, else the
    GA runner-up after the verification."""
    for label in (ga["pred_y"][j, i], ga["pred_y"][0, i], ecbm["pred_y"][j, i]):
        if int(label) != y:
            return int(label)
    order = np.argsort(probs_after)[::-1]
    return int(order[1] if order[0] == y else order[0])


def split_terms(scores, i, verified, y, r):
    image, bias, terms = scores.group_terms(i, verified, y, r)
    p = scores.probabilities(i, verified)
    total = image + bias + terms.sum()
    assert abs(total - (np.log(p[y]) - np.log(p[r]))) < 1e-6, "log-odds split does not add up"
    return {"image": float(image), "bias": float(bias), "terms": terms, "total": float(total)}


# ------------------------------------------------------------------ CUB figure
def cub_cases():
    classes, concepts, images, pkl_labels = cub_names(BUNDLE, "test")
    scores = GAScores(RUNS / f"cub_ga_s{SEED}" / "energies_test.npz")
    ga, ecbm, picked, counts = pick("cub", scores.groups)
    assert (pkl_labels == ga["labels"]).all()
    kinds = ("A", "B", "C", "D")
    rows = []
    for kind in kinds:
        i, j = picked[kind][0]
        verified = ga["subsets"][j]
        y = int(ga["labels"][i])
        p0, p1 = scores.probabilities(i, ()), scores.probabilities(i, verified)
        assert int(np.argmax(p1)) == ga["pred_y"][j, i] and int(np.argmax(p0)) == ga["pred_y"][0, i]
        r = rival_of(i, j, y, ga, ecbm, p1)
        before, after = split_terms(scores, i, (), y, r), split_terms(scores, i, verified, y, r)
        truth = ga["concepts"][i]
        rows.append(dict(kind=kind, case=int(i), subset=int(j), verified=list(verified), y=y, rival=r,
                         image=images[i], p0=p0, p1=p1, before=before, after=after,
                         ga_right=int((ga["pred_c"][0][i] == truth).sum()),
                         ecbm_right=int((ecbm["pred_c"][0][i] == truth).sum()), n_concepts=len(truth),
                         ecbm_before=int(ecbm["pred_y"][0, i]), ecbm_after=int(ecbm["pred_y"][j, i]),
                         ga_before=int(ga["pred_y"][0, i]), ga_after=int(ga["pred_y"][j, i]),
                         ecbm_ptrue=(float(ecbm["p_true"][0, i]), float(ecbm["p_true"][j, i]))))
    return rows, classes, concepts, scores, counts


def sentence(row, classes, concepts, scores):
    """Template explanation built only from the numbers in the bars."""
    y, r, k = row["y"], row["rival"], len(row["verified"])
    pa = int(np.argmax(row["p1"])); pb = int(np.argmax(row["p0"]))
    terms = row["after"]["terms"]
    top = [int(g) for g in np.argsort(-np.abs(terms))[:2]]

    def name(g):
        label = group_label(concepts, scores.groups[g])
        if g in row["verified"]:
            label += " = " + group_value(concepts, scores.groups[g], scores.concepts[row["case"]])
            return f"{label} ({signed(terms[g])}, " + ("đã xác minh)" if VI else "verified)")
        return f"{label} ({signed(terms[g])}, " + ("suy ra từ ảnh)" if VI else "inferred from the image)")

    a, b = species(classes[y]), species(classes[r])
    img0, img1 = row["before"]["image"], row["after"]["image"]
    if VI:
        first = (f"Chưa can thiệp, GA-ECBM chọn {species(classes[pb])} (p = {row['p0'][pb]:.2f}); sau khi xác minh {k} nhóm, "
                 f"mô hình chọn {species(classes[pa])} (p = {row['p1'][pa]:.2f}).")
        image_part = (f"số hạng ảnh giữ ở {signed(img1)}" if f"{signed(img0)}" == f"{signed(img1)}"
                      else f"số hạng ảnh đổi từ {signed(img0)} thành {signed(img1)}")
        second = (f"So giữa {a} và {b}, {image_part}; hai nhóm khái niệm đóng góp "
                  f"lớn nhất là {name(top[0])} và {name(top[1])}.")
    else:
        first = (f"Without intervention GA-ECBM predicts {species(classes[pb])} (p = {row['p0'][pb]:.2f}); after "
                 f"verifying {k} group{'s' if k > 1 else ''} it predicts {species(classes[pa])} (p = {row['p1'][pa]:.2f}).")
        image_part = (f"the image term stays at {signed(img1)}" if f"{signed(img0)}" == f"{signed(img1)}"
                      else f"the image term goes from {signed(img0)} to {signed(img1)}")
        second = (f"Between {a} and {b}, {image_part}; the two largest concept "
                  f"terms are {name(top[0])} and {name(top[1])}.")
    return first + " " + second


def mark(label, y):
    return label + ("  ✓" if label == y else "  ✗")


def wrap_label(text, width=24):
    """Bar label on at most two lines: the group name, then '= value ✓' when it is verified."""
    if len(text) <= width or " = " not in text:
        return text
    name, value = text.split(" = ", 1)
    return f"{name}\n= {value}"


def draw_cub(rows, classes, concepts, scores):
    """One block per case, placed in inches: image | inference text | log-odds bars, then the template sentence."""
    W, BLOCK, TOP = 5.9, 2.0, 0.22
    H = TOP + BLOCK * len(rows)
    fig = plt.figure(figsize=(W, H))
    box = lambda x, y, w, h: fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])   # y from the top, inches
    handles = None
    for index, row in enumerate(rows):
        y0 = TOP + index * BLOCK
        i, y, r = row["case"], row["y"], row["rival"]
        k = len(row["verified"])
        truth = species(classes[y])
        # image, case kind above, true label below
        ax = box(0.0, y0 + 0.17, 0.95, 0.95)
        ax.imshow(Image.open(row["image"]).convert("RGB").resize((256, 256)))
        ax.set_xticks([]); ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color(MUTED); side.set_linewidth(0.5)
        fig.text(0.0, 1 - (y0 + 0.13) / H, TXT["kind"][row["kind"]], fontsize=7, fontweight="bold", ha="left", va="bottom")
        fig.text(0.475 / W, 1 - (y0 + 1.16) / H, TXT["gt"].format(y=short(truth)), fontsize=6.3, ha="center", va="top", linespacing=1.1)
        # inference text
        top3 = np.argsort(row["p0"])[::-1][:3]
        pa = int(np.argmax(row["p1"]))
        lines = [(TXT["before"], "bold")]
        lines += [(("GA-ECBM: " if t == 0 else "                ") + f"{short(species(classes[c]))}  {row['p0'][c]:.2f}"
                   + ("  ✓" if c == y else ""), "normal") for t, c in enumerate(top3)]
        lines.append((f"{TXT['ecbm']}: " + mark(short(species(classes[row['ecbm_before']])), short(truth)), "normal"))
        lines.append((TXT["concepts_right"].format(g=row["ga_right"], e=row["ecbm_right"], n=row["n_concepts"]), "normal"))
        lines.append((TXT["after"].format(k=k, s="s" if k > 1 else ""), "bold"))
        lines.append((f"GA-ECBM: " + mark(short(species(classes[pa])), short(truth)) + f"  (p {row['p1'][pa]:.2f})", "normal"))
        lines.append((f"{TXT['ecbm']}: " + mark(short(species(classes[row['ecbm_after']])), short(truth)), "normal"))
        for t, (text, weight) in enumerate(lines):
            fig.text(1.02 / W, 1 - (y0 + 0.17 + t * 0.145) / H, text, fontsize=6.4, fontweight=weight, ha="left", va="top")
        # log-odds bars: image term, the 4 groups with the largest terms, the rest of the groups + b_y
        ax = box(3.97, y0 + 0.17, 1.88, 1.2)
        tb, ta = row["before"]["terms"], row["after"]["terms"]
        top = [int(g) for g in np.argsort(-np.maximum(np.abs(tb), np.abs(ta)))[:4]]
        rest = [g for g in range(len(tb)) if g not in top]
        labels = [TXT["image"]]
        for g in top:
            label = group_label(concepts, scores.groups[g])
            if g in row["verified"]:
                label += " = " + group_value(concepts, scores.groups[g], scores.concepts[i]) + TXT["verified_mark"]
            labels.append(wrap_label(label))
        labels.append(TXT["rest"].format(n=len(rest)))
        vb = [row["before"]["image"]] + [tb[g] for g in top] + [tb[rest].sum() + row["before"]["bias"]]
        va = [row["after"]["image"]] + [ta[g] for g in top] + [ta[rest].sum() + row["after"]["bias"]]
        pos = np.arange(len(labels))[::-1].astype(float)
        h1 = ax.barh(pos + 0.19, vb, height=0.36, color=BLUE_LIGHT, edgecolor="white", linewidth=0.4)
        h2 = ax.barh(pos - 0.19, va, height=0.36, color=BLUE, edgecolor="white", linewidth=0.4)
        handles = handles or (h1, h2)
        ax.axvline(0, color=INK, linewidth=0.6)
        ax.set_yticks(pos); ax.set_yticklabels(labels, fontsize=6.2, linespacing=1.05)
        ax.set_ylim(-0.6, len(labels) - 0.4)
        lim = max(1.0, np.abs(vb).max(), np.abs(va).max()) * 1.12
        ax.set_xlim(-lim, lim)
        ax.grid(axis="x", color=GRID, linewidth=0.5); ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=2)
        ax.tick_params(axis="x", length=2, pad=1)
        ax.set_xlabel(TXT["axis"], fontsize=6.2, labelpad=1.5)
        fig.text(2.8 / W, 1 - (y0 + 0.13) / H, f"{short(truth)}  vs  {short(species(classes[r]))}", fontsize=6.6,
                 fontweight="bold", ha="left", va="bottom")
        fig.text((W - 0.05) / W, 1 - (y0 + 0.13) / H, TXT["total"].format(x=f"{signed(row['before']['total'])}",
                 y=f"{signed(row['after']['total'])}"), fontsize=6.4, ha="right", va="bottom")
        # template sentence under the block
        text = "\n".join(textwrap.wrap(sentence(row, classes, concepts, scores), 132))
        fig.text(0.0, 1 - (y0 + 1.63) / H, text, fontsize=6.2, style="italic", ha="left", va="top", linespacing=1.15)
    fig.legend(handles, [TXT["bar_before"], TXT["bar_after"]], loc="upper right", ncol=2, frameon=False,
               fontsize=6.5, bbox_to_anchor=(1.0, 1.0), handlelength=1.2, borderaxespad=0.0)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "cases.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ CelebA cases (text table in the paper)
def celeba_cases():
    lines = (BUNDLE / "data/celeba_root/celeba/list_attr_celeba.txt").read_text().splitlines()
    names = lines[1].split()
    attr = np.array([[int(v) > 0 for v in line.split()[1:]] for line in lines[2:]], dtype=int)
    selected = [names.index(n) for n in CELEBA_VISIBLE + CELEBA_HIDDEN]
    # official label map (data/celeba.py): binary number of the 8 selected attributes, remapped to the sorted
    # values present in the whole dataset
    values = np.unique((attr[:, selected] * (1 << np.arange(7, -1, -1))).sum(1))
    decode = lambda label: [int(b) for b in format(int(values[label]), "08b")] if label < len(values) else None
    scores = GAScores(RUNS / f"cel_ga_s{SEED}" / "energies_test.npz")
    groups = [[k] for k in range(6)]
    ga, ecbm, picked, counts = pick("cel", groups)
    bits = np.array([decode(l)[:6] for l in ga["labels"]])
    assert (bits == ga["concepts"]).all(), "label map does not reproduce the concepts"
    out = {"counts": counts, "cases": []}
    attrs = CELEBA_VISIBLE + CELEBA_HIDDEN
    differ = lambda a, b: [attrs[t] for t in range(8) if decode(a)[t] != decode(b)[t]]
    for kind in ("A", "B"):
        i, j = picked[kind][0]
        verified = ga["subsets"][j]
        y = int(ga["labels"][i])
        p0, p1 = scores.probabilities(i, ()), scores.probabilities(i, verified)
        r = rival_of(i, j, y, ga, ecbm, p1)
        before, after = split_terms(scores, i, (), y, r), split_terms(scores, i, verified, y, r)
        entry = {"kind": kind, "case": int(i), "verified": [CELEBA_VISIBLE[g] + "=" + str(int(ga["concepts"][i][g]))
                                                             for g in verified],
                 "truth": {a: v for a, v in zip(attrs, decode(y))},
                 "ecbm": [int(ecbm["pred_y"][0, i]), int(ecbm["pred_y"][j, i])],
                 "ecbm_differs_from_truth": [differ(int(ecbm["pred_y"][0, i]), y), differ(int(ecbm["pred_y"][j, i]), y)],
                 "ga": [int(ga["pred_y"][0, i]), int(ga["pred_y"][j, i])],
                 "ga_differs_from_truth": [differ(int(ga["pred_y"][0, i]), y), differ(int(ga["pred_y"][j, i]), y)],
                 "ga_p_pred": [float(p0.max()), float(p1.max())], "ga_p_true": [float(p0[y]), float(p1[y])],
                 "ecbm_p_true": [float(ecbm["p_true"][0, i]), float(ecbm["p_true"][j, i])],
                 "rival": r, "rival_differs_from_truth": differ(r, y),
                 "image_term": [before["image"], after["image"]], "bias": after["bias"],
                 "concept_terms_before": {CELEBA_VISIBLE[g]: float(before["terms"][g]) for g in range(6)},
                 "concept_terms_after": {CELEBA_VISIBLE[g]: float(after["terms"][g]) for g in range(6)},
                 "total": [before["total"], after["total"]],
                 "ga_concepts_right": int((ga["pred_c"][0][i] == ga["concepts"][i]).sum()),
                 "ecbm_concepts_right": int((ecbm["pred_c"][0][i] == ecbm["concepts"][i]).sum()),
                 "ecbm_concepts_after": [CELEBA_VISIBLE[g] + "=" + str(int(ecbm["pred_c"][j][i][g])) for g in range(6)],
                 "ga_concepts_after": [CELEBA_VISIBLE[g] + "=" + str(int(ga["pred_c"][j][i][g])) for g in range(6)]}
        out["cases"].append(entry)
    return out


def main(argv=None):
    global RUNS, BUNDLE, OUT, JSON_OUT, VI
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default="results/runs", help="one folder per run")
    parser.add_argument("--bundle", default="../vast_bundle", help="folder with ECBM/ and data/")
    parser.add_argument("--out", default="paper/figures")
    parser.add_argument("--json", default="results/paper_cases.json")
    parser.add_argument("--lang", default="en", choices=("en", "vi"))
    options = parser.parse_args(argv)
    VI = options.lang == "vi"
    RUNS, BUNDLE, OUT, JSON_OUT = (Path(options.runs), Path(options.bundle).expanduser(), Path(options.out),
                                   Path(options.json))
    TXT.clear()
    TXT.update({k: v[1] if VI else v[0] for k, v in TEXTS.items()})
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    rows, classes, concepts, scores, counts = cub_cases()
    draw_cub(rows, classes, concepts, scores)
    report = {"cub_counts": counts, "cub": []}
    for row in rows:
        report["cub"].append({
            "kind": row["kind"], "case": row["case"], "true": species(classes[row["y"]]),
            "rival": species(classes[row["rival"]]),
            "verified": [group_label(concepts, scores.groups[g]) + " = " +
                         group_value(concepts, scores.groups[g], scores.concepts[row["case"]]) for g in row["verified"]],
            "ga_top3_before": [(species(classes[c]), round(float(row["p0"][c]), 3)) for c in np.argsort(row["p0"])[::-1][:3]],
            "ga_after": (species(classes[int(np.argmax(row["p1"]))]), round(float(row["p1"].max()), 3)),
            "ecbm": [species(classes[row["ecbm_before"]]), species(classes[row["ecbm_after"]])],
            "ecbm_p_true": row["ecbm_ptrue"], "concepts_right": [row["ga_right"], row["ecbm_right"], row["n_concepts"]],
            "image_term": [row["before"]["image"], row["after"]["image"]], "total": [row["before"]["total"], row["after"]["total"]],
            "sentence": sentence(row, classes, concepts, scores)})
    report["celeba"] = celeba_cases()
    JSON_OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=float))
    print(f"wrote {OUT / 'cases.pdf'} and {JSON_OUT}")


if __name__ == "__main__":
    main()
