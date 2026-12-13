"""Verified-concept subsets, shared by every model of a dataset.

CUB: 28 concept groups, ratios 0, 0.1, ..., 1, five random subsets per ratio (one for 0 and 1), drawn with
random.Random(2024): 47 subsets, the same as in the Kaggle score notebooks. CelebA: 6 single concepts (the official
CelebA intervention is per concept), all 64 subsets. Verified concepts take their annotated value.
"""
import itertools
import random

CUB_RATIOS = [round(0.1 * i, 1) for i in range(11)]
CUB_REPEATS = 5
PLAN_SEED = 2024


def intervention_plan(dataset, n_groups):
    """[(ratio, sorted verified groups)], shared by every model of a dataset."""
    if dataset == "cub":
        rng = random.Random(PLAN_SEED)
        plan = []
        for ratio in CUB_RATIOS:
            count = int(round(ratio * n_groups))
            repeats = 1 if count in (0, n_groups) else CUB_REPEATS
            plan += [(ratio, sorted(rng.sample(range(n_groups), count))) for _ in range(repeats)]
        return plan
    return [(round(k / n_groups, 4), list(subset)) for k in range(n_groups + 1)
            for subset in itertools.combinations(range(n_groups), k)]


def group_index(groups, n_concepts):
    """Tensor [K]: group of each concept."""
    import torch
    group_of = torch.zeros(n_concepts, dtype=torch.long)
    for g, indices in enumerate(groups):
        group_of[indices] = g
    return group_of
