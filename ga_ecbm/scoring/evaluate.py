"""One model on every verified-concept subset of the plan: curve, intervention AUC, harm and help, per-case arrays.

Metrics per subset: those of metrics.summarize, plus the harm rate (right without intervention, wrong after) and the
help rate (wrong without intervention, right after). The curve averages the subsets of one verified ratio; the
intervention AUC is the trapezoid area under the mean class accuracy over the verified ratio, divided by the ratio
range.
"""
import time

import numpy as np

from ga_ecbm.scoring.ecbm_inference import MAX_STEPS
from ga_ecbm.scoring.metrics import summarize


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
