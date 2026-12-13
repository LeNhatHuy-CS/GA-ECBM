"""ECBM inference as in the official GradientInference.py, on precomputed backbone features.

official    GradientInference.run_optim: Adam lr 0.1 on c_prob / y_prob, stop on the batch-mean E_class
            (EarlyStopping patience 10, delta 1), weights 1 : 1 : 0.01 (configs/*_inference.json); intervention
            round 2: verified logits (one-hot - 0.5) * 10, y reset, weights 0 : 0 : 3.
keep_image  same round 1; round 2 keeps the image terms: weights 1 : 1 : 3 (our control, not part of ECBM).
The backbone runs once (the official script reruns it at every step: same computation); the chunks are the official
batches (64 for CUB, 512 for CelebA), since the stopping rule uses the batch mean.
"""
ROUND1 = (1.0, 1.0, 0.01)                                     # lambda_xy, lambda_xc, lambda_cy of *_inference.json
ROUND2 = {"official": (0.0, 0.0, 3.0), "keep_image": (1.0, 1.0, 3.0)}
MAX_STEPS = 10000                                             # safety cap; the official loop has none


def official_run_optim(head, features, lambdas, concept_logits=None):
    """GradientInference.run_optim on precomputed backbone features (same loop, same stopping rule).

    Returns p(y) [B, C], p(c_k = 1) [B, K], the concept logits [B, K, 2] (start of round 2) and the number of steps.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from utils import EarlyStopping
    count, device = len(features), features.device
    head.c_prob = nn.Parameter(torch.zeros(count, head.n_concepts, 2, device=device) if concept_logits is None
                               else concept_logits.clone())
    head.y_prob = nn.Parameter(torch.zeros(count, head.num_classes, 1, device=device))
    optimizer = torch.optim.Adam([{"params": [head.c_prob], "lr": 0.1}, {"params": [head.y_prob], "lr": 0.1}])
    stop = EarlyStopping(patience=10)
    lambda_xy, lambda_xc, lambda_cy = lambdas
    steps = 0
    with torch.enable_grad():
        while True:
            head.eval()
            optimizer.zero_grad()
            xy_en, cy_en, c_en, _ = head(features, None, False, use_cy=True)
            cpt_loss = sum(c_en[:, i, :].mean() for i in range(c_en.shape[1]))
            loss = lambda_xy * xy_en.mean() + lambda_xc * cpt_loss + lambda_cy * cy_en.mean()
            stop(xy_en.mean().detach(), None)
            loss.backward()
            optimizer.step()
            steps += 1
            if stop.early_stop or steps >= MAX_STEPS:
                break
    return (F.softmax(head.y_prob.detach(), dim=-2)[:, :, 0], F.softmax(head.c_prob.detach(), dim=-1)[:, :, 1],
            head.c_prob.detach().clone(), steps)


def ecbm_predictor(head, features, concepts, device, chunk, round2, first_round):
    """predict(mask, k) -> (p(y) [N, C], p(c = 1) [N, K], steps per chunk) for one ECBM scoring variant.

    first_round: list shared by the variants of one run, filled by the call without intervention (round 1 is the same
    for every variant, so it runs once).
    """
    import torch
    import torch.nn.functional as F
    head.requires_grad_(False)

    def predict(mask, k):
        probs_y, probs_c, steps = [], [], []
        for b, start in enumerate(range(0, len(features), chunk)):
            x = features[start:start + chunk].to(device)
            if mask is None:
                if len(first_round) > b:                      # round 1 already run by an earlier variant
                    y, c, n = first_round[b]["y"], first_round[b]["c"], first_round[b]["steps"]
                else:
                    y, c, logits, n = official_run_optim(head, x, ROUND1)
                    first_round.append({"y": y, "c": c, "logits": logits, "steps": n})
            else:
                logits = first_round[b]["logits"].clone()
                m = mask[start:start + chunk].to(device)
                target = (F.one_hot(concepts[start:start + chunk].to(device), 2).float() - 0.5) * 10
                logits[m] = target[m]
                y, c, _, n = official_run_optim(head, x, round2, concept_logits=logits)
            probs_y.append(y.cpu())
            probs_c.append(c.cpu())
            steps.append(n)
        return torch.cat(probs_y), torch.cat(probs_c), steps
    return predict
