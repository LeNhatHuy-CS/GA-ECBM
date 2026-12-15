"""CBM / CEM inference: one pass of the label head per intervention (ga_ecbm.baselines).

replace   the probabilities of the verified concepts are set to the given answers, the label is recomputed; the
          unverified concepts keep their predictions (the intervention of the official CEM code).
"""
CBM_DECODERS = {"replace": None}


def cbm_predictor(model, heads, answers, device):
    """predict(mask, k) -> (p(y) [N, C], p(c = 1) [N, K], None) from the precomputed outputs of model.heads()."""
    import torch

    def predict(mask, k):
        probs_y, probs_c = [], []
        with torch.no_grad():
            for start in range(0, len(heads[0]), 256):
                part = slice(start, start + 256)
                chunk = tuple(h[part].to(device) for h in heads)
                m = v = None
                if mask is not None:
                    m, v = mask[part].to(device), answers[part].to(device)
                p_y, p_c = model.predict(chunk, m, v)
                probs_y.append(p_y.float().cpu())
                probs_c.append(p_c.float().cpu())
        return torch.cat(probs_y), torch.cat(probs_c), None
    return predict
