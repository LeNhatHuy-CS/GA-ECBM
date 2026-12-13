"""Macro F1 of the class and of the concepts, from predicted and true labels (numpy only, shared by score.py and collect.py).

- class_f1_macro: F1 of every class present in the true labels, averaged (a class that is never true but is predicted
  only lowers the precision of the true classes; CUB val has all 200 classes, CelebA val 129 of 256).
- concept_f1_macro: for every binary concept, the mean F1 of its two states (present / absent), then the mean over
  concepts (the same rule as the Derm7pt tables, where each concept group is averaged over its states).
"""
import numpy as np


def f1_per_label(true, pred, labels):
    """F1 of each label in `labels` (0 when the label is neither predicted right nor ever true)."""
    true, pred = np.asarray(true), np.asarray(pred)
    scores = []
    for label in labels:
        tp = np.sum((pred == label) & (true == label))
        fp = np.sum((pred == label) & (true != label))
        fn = np.sum((pred != label) & (true == label))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return np.array(scores, dtype=float)


def class_f1_macro(labels, pred_y):
    """Macro F1 over the classes present in `labels`."""
    labels = np.asarray(labels)
    return float(f1_per_label(labels, pred_y, np.unique(labels)).mean())


def concept_f1_macro(concepts, pred_c):
    """Mean over concepts of the macro F1 of the two states; concepts and pred_c are (cases, concepts) of 0 / 1."""
    concepts, pred_c = np.asarray(concepts), np.asarray(pred_c)
    return float(np.mean([f1_per_label(concepts[:, j], pred_c[:, j], (0, 1)).mean() for j in range(concepts.shape[1])]))


def from_cases(path):
    """(class_f1_macro, concept_f1_macro) without intervention, from a cases_<split>_<variant>.npz of score.py."""
    cases = np.load(path)
    n = int(cases["n_concepts"])
    assert cases["ratios"][0] == 0, "the first subset of the plan must be the empty one (no intervention)"
    concepts = np.unpackbits(cases["concepts"], axis=1)[:, :n]
    pred_c = np.unpackbits(cases["pred_c"][0], axis=1)[:, :n]
    return class_f1_macro(cases["labels"], cases["pred_y"][0]), concept_f1_macro(concepts, pred_c)
