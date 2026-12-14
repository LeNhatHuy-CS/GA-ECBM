"""Verified-concept subsets, shared by every model of a dataset.

CUB: 28 concept groups, ratios 0, 0.1, ..., 1, five random subsets per ratio (one for 0 and 1), drawn with
random.Random(2024): 47 subsets, the same as in the Kaggle score notebooks. CelebA: 6 single concepts (the official
CelebA intervention is per concept), all 64 subsets. Verified concepts take their annotated value, or with
noisy_answers a wrong value for a fraction of the (case, group) pairs (the verifier makes mistakes).
"""
import itertools
import random

CUB_RATIOS = [round(0.1 * i, 1) for i in range(11)]
CUB_REPEATS = 5
PLAN_SEED = 2024
NOISE_SEED = 2027                       # draws of noisy_answers; fixed, the same for every model and seed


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


def noisy_answers(concepts, groups, rate, seed=NOISE_SEED):
    """Answers of a verifier who gets a fraction `rate` of the groups wrong: (values [N, K] long, wrong [N, G] bool).

    For every case n and group g, one uniform number u[n, g] and one donor case d[n, g] are drawn once from `seed`,
    whatever the rate. The pair is answered wrongly when u[n, g] < rate: group g then takes the values of the donor,
    a case whose values of g differ from those of n (CUB: another bird's annotation of the group, e.g. its wing
    colours; CelebA, one binary concept per group: the flipped value). So the answer is wrong but plausible; the wrong
    pairs at a smaller rate stay wrong, with the same answer, at a larger rate; and every model, seed and verified
    subset sees the same answers (the draws depend only on the case order, the annotations and the seed). Which pairs
    are verified is decided by the plan, as without noise. rate = 0 gives the annotations back. A group whose values
    are the same in every case has no wrong answer (never on CUB or CelebA; only on tiny test sets).
    """
    import numpy as np
    import torch
    truth = concepts.cpu().numpy()
    count = len(truth)
    rng = np.random.default_rng(seed)
    draws = rng.random((count, len(groups)))
    donor_draws = rng.random((count, len(groups)))
    wrong = draws < rate
    values = truth.copy()
    for g, index in enumerate(groups):
        part = truth[:, index]
        _, pattern, sizes = np.unique(part, axis=0, return_inverse=True, return_counts=True)
        pattern = pattern.reshape(-1)
        order = np.argsort(pattern, kind="stable")                   # cases grouped by their values of g
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        others = count - sizes[pattern]                               # cases with other values of g
        wrong[:, g] &= others > 0             # only when every case has the same values of g (tiny test sets)
        pick = np.minimum((donor_draws[:, g] * others).astype(int), np.maximum(others - 1, 0))
        position = np.where(pick < starts[pattern], pick, pick + sizes[pattern])   # skip the case's own block
        donor = order[np.minimum(position, count - 1)]
        values[:, index] = np.where(wrong[:, g][:, None], part[donor], part)
    return torch.as_tensor(values, dtype=concepts.dtype), torch.as_tensor(wrong)
