"""GA-ECBM inference in closed form (no optimisation).

posterior   marginal p(y | x, c_S) and p(c_k | x, c_S), image weight w(k) learned;
map         joint MAP decision over (y, c);
gate_off    posterior with w(k) = 1 for every k.
"""
GA_DECODERS = {"posterior": ("posterior", True), "map": ("map", True), "gate_off": ("posterior", False)}


def ga_predictor(model, energies, concepts, device, decode, use_gate):
    """predict(mask, k) -> (p(y) [N, C], p(c = 1) [N, K], None) from precomputed (E_class, E_concept)."""
    import torch
    import torch.nn.functional as F
    e_class_all, e_concept_all = energies

    def predict(mask, k):
        probs_y, probs_c = [], []
        with torch.no_grad():
            for start in range(0, len(e_class_all), 256):
                part = slice(start, start + 256)
                e_class, e_concept = e_class_all[part].to(device), e_concept_all[part].to(device)
                m = v = weight = None
                if mask is not None:
                    m, v = mask[part].to(device), concepts[part].to(device)
                    counts = torch.full((len(e_class),), k, dtype=torch.long, device=device)
                    weight = model.gate(counts) if use_gate else torch.ones(len(e_class), device=device)
                if decode == "map":
                    y, c = model.map_decode(e_class, e_concept, m, v, weight)
                    probs_y.append(F.one_hot(y, e_class.shape[1]).float().cpu())
                    probs_c.append(c.float().cpu())
                else:
                    log_p_y, p_c = model.posterior(e_class, e_concept, m, v, weight)
                    probs_y.append(log_p_y.exp().cpu())
                    probs_c.append(p_c.cpu())
        return torch.cat(probs_y), torch.cat(probs_c), None
    return predict
