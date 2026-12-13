"""Qualitative analysis of concept intervention, from the scored files (no GPU, no network).

Usage:
  python -m ga_ecbm.analysis.qualitative --runs results/runs --split test --seed 42 [--dataset cub] [--out DIR]
      [--bundle DIR] [--per-kind 3]
  --bundle: folder with the official clone (ECBM/) and the data (data/raw/CUB_200_2011, data/CUB), as built by
  scripts/vast/build_bundle.sh; needed for CUB class names, concept names and images.

Reads, for one seed of one dataset, the per-case files written by the scoring (ga_ecbm.scoring.score):
  <ga job>/cases_<split>_posterior.npz, <ecbm job>/cases_<split>_official.npz   predictions for every verified subset
  <ga job>/energies_<split>.npz                                                  E_class, E_concept, theta, b_y, w(k)
and picks cases of four kinds (the same subsets and cases for both models):
  A  ECBM right -> wrong after verifying concept groups it had already predicted right; GA-ECBM stays right
  B  GA-ECBM wrong -> right after verifying groups it had predicted wrong (on CUB usually two close species)
  C  GA-ECBM right -> wrong (failure case)
  D  GA-ECBM wrong before and still wrong with every concept group verified (failure case; the LaTeX table uses D
     only when there is no C case: on CUB val seed 42 there was none, harm being about 0.03%)
For every chosen case the GA-ECBM log-odds between two labels is split into the image term w(k)·(-E_class), b_y and
one term per concept group; the split is checked against the stored prediction. Output (in --out):
  qualitative_<dataset>_<split>_s<seed>.md      tables and template explanations
  qualitative_<dataset>_<split>_s<seed>.tex     LaTeX table in the layout of a qualitative comparison (Case / Image,
                                                Methods and Explanations), images in images/
Without energies_<split>.npz only the case lists are written.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np



# ---------------------------------------------------------------- inputs
def load_cases(path):
    """cases_<split>_<variant>.npz -> dict: labels [N], concepts [N, K], subsets [S] (group lists), pred_y [S, N],
    p_true [S, N], pred_c [S, N, K]."""
    z = np.load(path)
    k = int(z["n_concepts"])
    return {"labels": z["labels"].astype(int), "concepts": np.unpackbits(z["concepts"], axis=1)[:, :k].astype(int),
            "subsets": [tuple(g) for g in json.loads(str(z["subsets"]))], "ratios": z["ratios"],
            "pred_y": z["pred_y"].astype(int), "p_true": z["p_true"].astype(np.float64),
            "pred_c": np.unpackbits(z["pred_c"], axis=2)[:, :, :k].astype(int)}


class GAScores:
    """GA-ECBM score of energies_<split>.npz, split into image, b_y and per-concept terms (as GAECBM.posterior)."""

    def __init__(self, path):
        z = np.load(path)
        k = int(z["n_concepts"])
        self.e_class = z["e_class"].astype(np.float64)
        self.e_concept = z["e_concept"].astype(np.float64)                     # [N, K, 2]
        self.theta = z["theta"].astype(np.float64)                             # [C, K]
        self.bias = z["label_bias"].astype(np.float64)
        self.gate = z["gate"].astype(np.float64)
        self.groups = [list(g) for g in json.loads(str(z["groups"]))]
        self.labels = z["labels"].astype(int)
        self.concepts = np.unpackbits(z["concepts"], axis=1)[:, :k].astype(int)

    def parts(self, i, verified):
        """(image [C], bias [C], per concept [K, C]) of case i with the concept groups `verified` fixed to the truth."""
        t1 = -self.e_concept[i, :, 1][:, None] + self.theta.T                 # [K, C]: concept = 1
        t0 = np.broadcast_to(-self.e_concept[i, :, 0][:, None], t1.shape)      # concept = 0
        per = np.logaddexp(t0, t1)
        index = [k for g in verified for k in self.groups[g]]
        if index:
            truth = self.concepts[i][:, None] == 1
            per[index] = np.where(truth, t1, t0)[index]
        return -self.gate[len(verified)] * self.e_class[i], self.bias, per

    def probabilities(self, i, verified):
        image, bias, per = self.parts(i, verified)
        logit = image + bias + per.sum(0)
        p = np.exp(logit - logit.max())
        return p / p.sum()

    def group_terms(self, i, verified, a, b):
        """Log-odds of label a over label b: image, b_y and one value per concept group."""
        image, bias, per = self.parts(i, verified)
        return image[a] - image[b], bias[a] - bias[b], np.array([per[g, a].sum() - per[g, b].sum()
                                                                 for g in self.groups])


# ---------------------------------------------------------------- names
def cub_names(bundle, split):
    """Class names [200], concept names [112], image paths [N] (in loader order: the val / test loaders do not shuffle)."""
    import pickle
    sys.path.insert(0, str(Path(bundle) / "ECBM" / "data"))
    import cub_stats
    concepts = list(np.array(cub_stats.CONCEPT_SEMANTICS)[cub_stats.SELECTED_CONCEPTS])
    classes = [line.split()[1].split(".", 1)[1].replace("_", " ") for line in
               (Path(bundle) / "data" / "raw" / "CUB_200_2011" / "classes.txt").read_text().splitlines()]
    with open(Path(bundle) / "data" / "CUB" / f"{split}.pkl", "rb") as stream:
        records = pickle.load(stream)
    images = [Path(bundle) / "data" / "CUB" / "images" / Path(r["img_path"]).parent.name / Path(r["img_path"]).name
              for r in records]
    labels = np.array([r["class_label"] for r in records])
    return classes, concepts, images, labels


def generic_names(n_classes, n_concepts):
    return [f"class {c}" for c in range(n_classes)], [f"concept {k}" for k in range(n_concepts)], None, None


def group_name(concepts, group):
    name = concepts[group[0]]
    return name.split("::")[0] if "::" in name else name


def group_value(concepts, group, values):
    """Readable value of a group: the active concepts of a multi-concept group; for a single concept its value or
    "not <value>" (CUB "has_eye_color::black" -> black / not black), or yes / no when it has no value part (CelebA)."""
    if len(group) == 1:
        name = concepts[group[0]]
        if "::" in name:
            value = name.split("::", 1)[1]
            return value if values[group[0]] else f"not {value}"
        return "yes" if values[group[0]] else "no"
    on = [concepts[k].split("::", 1)[1] if "::" in concepts[k] else concepts[k] for k in group if values[k]]
    return "/".join(on) if on else "none"


# ---------------------------------------------------------------- case selection
def select(ga, ecbm, per_kind, ecbm_concepts0=None):
    """Candidate (kind, case, subset index) lists, most informative first. Only subsets with at least one group."""
    y = ga["labels"]
    assert (ecbm["labels"] == y).all() and ga["subsets"] == ecbm["subsets"], "GA and ECBM files must match"
    ga0, ec0 = ga["pred_y"][0] == y, ecbm["pred_y"][0] == y
    truth = ga["concepts"]
    found = {"A": [], "B": [], "C": [], "D": []}
    full = max(range(len(ga["subsets"])), key=lambda j: len(ga["subsets"][j]))      # every group verified
    for i in np.flatnonzero(~ga0 & (ga["pred_y"][full] != y)):                       # D, lowest p(true) first
        found["D"].append((float(1 - ga["p_true"][full, i]), i, full))
    for j, subset in enumerate(ga["subsets"]):
        if not subset:
            continue
        ga1, ec1 = ga["pred_y"][j] == y, ecbm["pred_y"][j] == y
        for i in np.flatnonzero(ga0 & ec0 & ~ec1 & ga1):                      # A
            # the verified groups were already right in ECBM's own prediction: no new information for ECBM
            if ecbm_concepts0 is not None and not all((ecbm_concepts0[i, g] == truth[i, g]).all() for g in subset):
                continue
            found["A"].append((float(ga["p_true"][j, i] - ecbm["p_true"][j, i]), i, j))
        for i in np.flatnonzero(~ga0 & ga1):                                   # B
            wrong = [g for g in subset if (ga["pred_c"][0][i, g] != truth[i, g]).any()]
            if not wrong:
                continue
            gain = float(ga["p_true"][j, i] - ga["p_true"][0, i])
            found["B"].append((gain, i, j))
        for i in np.flatnonzero(ga0 & ~ga1):                                   # C
            found["C"].append((float(ga["p_true"][0, i] - ga["p_true"][j, i]), i, j))
    out = {}
    for kind, rows in found.items():
        rows.sort(key=lambda r: (len(ga["subsets"][r[2]]), -r[0]))          # fewest verified groups, largest change
        seen, picked = set(), []
        for _, i, j in rows:
            if i in seen:
                continue
            seen.add(i)
            picked.append((int(i), int(j)))
            if len(picked) == per_kind:
                break
        out[kind] = picked
    return out, {kind: len({i for _, i, _ in rows}) for kind, rows in found.items()}


# ---------------------------------------------------------------- explanations
def explain(scores, i, verified, classes, concepts, top=2):
    """Template explanation of the GA-ECBM decision for case i with `verified` groups fixed to the truth."""
    p = scores.probabilities(i, verified)
    a, b = (int(x) for x in np.argsort(p)[::-1][:2])
    image, bias, terms = scores.group_terms(i, verified, a, b)
    order = np.argsort(terms)
    pro = [g for g in order[::-1] if terms[g] > 0.05][:top]
    con = [g for g in order if terms[g] < -0.05][:top]

    def say(g):
        group = scores.groups[g]
        if g in verified:
            return f"{group_name(concepts, group)} = {group_value(concepts, group, scores.concepts[i])} (verified, {abs(terms[g]):.2f})"
        return f"{group_name(concepts, group)} (from the image, {abs(terms[g]):.2f})"

    text = (f"predicts **{classes[a]}** ({p[a]:.2f}) rather than {classes[b]} ({p[b]:.2f}); "
            f"the image favors {classes[a] if image > 0 else classes[b]} ({abs(image):.2f})")
    if pro:
        text += f"; concepts for {classes[a]}: " + "; ".join(say(g) for g in pro)
    if con:
        text += f"; concepts for {classes[b]}: " + "; ".join(say(g) for g in con)
    return text + ".", a, b, image, bias, terms


TITLES = {"A": "ECBM right → wrong after verifying concepts it already had right; GA-ECBM stays right",
          "B": "GA-ECBM wrong → right after verifying concepts it had wrong",
          "C": "GA-ECBM right → wrong (failure case)",
          "D": "GA-ECBM still wrong with every concept group verified (failure case, used when C is empty)"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default=os.environ.get("RUNS", "results/runs"), help="one folder per run")
    parser.add_argument("--bundle", default=os.environ.get("BUNDLE", "../vast_bundle"),
                        help="folder with ECBM/ and data/ (CUB names and images)")
    parser.add_argument("--dataset", default="cub", choices=("cub", "celeba"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-kind", type=int, default=3)
    parser.add_argument("--out", default=None)
    options = parser.parse_args()
    runs = Path(options.runs).expanduser()
    prefix = {"cub": "cub", "celeba": "cel"}[options.dataset]
    ga_dir, ecbm_dir = runs / f"{prefix}_ga_s{options.seed}", runs / f"{prefix}_ecbm_s{options.seed}"
    out = Path(options.out or runs / "qualitative").expanduser()
    out.mkdir(parents=True, exist_ok=True)
    ga = load_cases(ga_dir / f"cases_{options.split}_posterior.npz")
    ecbm = load_cases(ecbm_dir / f"cases_{options.split}_official.npz")
    energies = ga_dir / f"energies_{options.split}.npz"
    scores = GAScores(energies) if energies.exists() else None
    # every class of the model (an explanation names the two most likely ones, which need not occur as labels)
    n_classes = scores.e_class.shape[1] if scores else int(max(ga["labels"].max(), ga["pred_y"].max(),
                                                                ecbm["pred_y"].max())) + 1
    if options.dataset == "cub":
        classes, concepts, images, pkl_labels = cub_names(Path(options.bundle).expanduser(), options.split)
        assert len(images) == len(ga["labels"]) and (pkl_labels == ga["labels"]).all(), "case order differs from the pkl"
    else:
        classes, concepts, images, _ = generic_names(n_classes, ga["concepts"].shape[1])
    groups = scores.groups if scores else None
    if groups is None and options.dataset == "cub":
        import collections
        grouped = collections.defaultdict(list)
        for k, name in enumerate(concepts):
            grouped[name.split("::")[0]].append(k)
        groups = list(grouped.values())
    elif groups is None:
        groups = [[k] for k in range(ga["concepts"].shape[1])]
    # ECBM concept predictions at ratio 0, for the "already right" condition of kind A
    ecbm0 = ecbm["pred_c"][0]

    class Grouped:
        """Index a [.., K] array by group: x[i, g] -> the concepts of group g."""
        def __init__(self, array):
            self.array = array

        def __getitem__(self, item):
            i, g = item
            return self.array[i][groups[g]]

    ga_view = dict(ga, concepts=Grouped(ga["concepts"]), pred_c=[Grouped(p) for p in ga["pred_c"]])
    ecbm_view = dict(ecbm, concepts=Grouped(ecbm["concepts"]), pred_c=[Grouped(p) for p in ecbm["pred_c"]])
    picked, counts = select(ga_view, ecbm_view, options.per_kind, Grouped(ecbm0))

    lines = [f"# Qualitative cases: {options.dataset.upper()} {options.split}, seed {options.seed}", "",
             f"Cases with at least one subset of each kind: " + ", ".join(f"{k} {v}" for k, v in counts.items()) +
             f" (of {len(ga['labels'])} cases, {len(ga['subsets']) - 1} verified subsets).", ""]
    if scores is not None:
        worst = 0.0
        for kind in picked:
            for i, j in picked[kind]:
                worst = max(worst, abs(scores.probabilities(i, ga["subsets"][j])[ga["labels"][i]] - ga["p_true"][j, i]))
                assert int(np.argmax(scores.probabilities(i, ga["subsets"][j]))) == ga["pred_y"][j, i]
        lines += [f"Recomputed GA-ECBM posterior vs stored p(true label): max difference {worst:.1e} (stored in float16).", ""]
    tex_rows = []
    tex_kinds = ("A", "B", "C") if picked["C"] else ("A", "B", "D")         # one failure kind in the table
    for kind in ("A", "B", "C", "D"):
        lines += [f"## {kind}. {TITLES[kind]}", ""]
        for i, j in picked[kind]:
            verified = ga["subsets"][j]
            y = int(ga["labels"][i])
            names = ", ".join(f"{group_name(concepts, groups[g])} = {group_value(concepts, groups[g], ga['concepts'][i])}"
                              for g in verified)
            lines.append(f"**Case {i}** — GT **{classes[y]}**; verified ({len(verified)} groups): {names}.")
            for label, z in (("ECBM", ecbm), ("GA-ECBM", ga)):
                lines.append(f"- {label}: {classes[z['pred_y'][0, i]]} → {classes[z['pred_y'][j, i]]} "
                             f"(p(GT) {z['p_true'][0, i]:.2f} → {z['p_true'][j, i]:.2f})")
            if images is not None:
                lines.append(f"- image: `{images[i].relative_to(Path(options.bundle).expanduser())}`")
            if scores is not None:
                before, *_ = explain(scores, i, (), classes, concepts)
                after, *_ = explain(scores, i, verified, classes, concepts)
                lines += [f"- GA-ECBM before: {before}", f"- GA-ECBM after: {after}"]
                if kind in tex_kinds:
                    tex_rows.append((kind, i, j, y, before, after))
            lines.append("")
    stem = f"qualitative_{options.dataset}_{options.split}_s{options.seed}"
    (out / f"{stem}.md").write_text("\n".join(lines))
    if scores is not None and images is not None:
        write_tex(out, stem, tex_rows, ga, ecbm, classes, concepts, groups, images)
    print(f"wrote {out / (stem + '.md')}" + ("" if scores else " (no energies file: case lists only)"))


def latex(text):
    text = text.replace("**", "")
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"),
                 ("→", "$\\rightarrow$")):
        text = text.replace(a, b)
    return text


def write_tex(out, stem, rows, ga, ecbm, classes, concepts, groups, images):
    """LaTeX table: Case / Image | Methods and Explanations (ECBM line, GA-ECBM before / after)."""
    from PIL import Image
    folder = out / "images"
    folder.mkdir(exist_ok=True)
    body = []
    for kind, i, j, y, before, after in rows:
        name = f"{stem}_case{i}.jpg"
        Image.open(images[i]).convert("RGB").resize((240, 240)).save(folder / name, quality=90)
        verified = ga["subsets"][j]
        names = "; ".join(f"{group_name(concepts, groups[g])} = {group_value(concepts, groups[g], ga['concepts'][i])}"
                          for g in verified)
        ecbm_line = (f"[ECBM]: {classes[ecbm['pred_y'][0, i]]} → {classes[ecbm['pred_y'][j, i]]} "
                     f"(p(GT) {ecbm['p_true'][0, i]:.2f} → {ecbm['p_true'][j, i]:.2f})")
        body.append(
            f"\\begin{{tabular}}[t]{{c}}Case {i} ({kind})\\\\GT: \\texttt{{{latex(classes[y])}}}\\\\"
            f"\\includegraphics[width=0.22\\linewidth]{{images/{name}}}\\end{{tabular}} &\n"
            f"\\textbf{{Verified:}} {latex(names)}.\\newline {latex(ecbm_line)}\\newline\n"
            f"\\textbf{{[GA-ECBM] before:}} {latex(before)}\\newline\n"
            f"\\textbf{{[GA-ECBM] after:}} {latex(after)} \\\\ \\midrule")
    (out / f"{stem}.tex").write_text(
        "% generated by ga_ecbm.analysis.qualitative; needs \\usepackage{booktabs,graphicx}\n"
        "\\begin{table}[t]\\centering\\footnotesize\n"
        "\\caption{Qualitative comparison of ECBM and GA-ECBM under concept intervention.}\n"
        "\\begin{tabular}{p{0.26\\linewidth}p{0.68\\linewidth}}\\toprule\n"
        "Case / Image & Methods and Explanations \\\\ \\midrule\n" + "\n".join(body).removesuffix(" \\midrule") +
        "\n\\bottomrule\\end{tabular}\\end{table}\n")


if __name__ == "__main__":
    main()
