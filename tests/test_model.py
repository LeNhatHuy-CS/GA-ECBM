"""GA-ECBM: closed form, equality with the Kaggle code, ablation switches."""
import importlib.util
import itertools

import numpy as np

from helpers import EMB, HID, batch, losses, make_args, seed

REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def test_posterior_and_map_match_brute_force(official):
    """posterior() and map_decode() equal the enumeration of every concept vector."""
    import torch
    from ga_ecbm.model import GAECBM
    seed(0)
    model = GAECBM(make_args("celeba", cpt_size=4, n_classes=3), EMB, 4, HID, 3)
    with torch.no_grad():
        model.theta.normal_()
        model.label_bias.normal_()
    e_class, e_concept = torch.randn(3, 3), torch.randn(3, 4, 2)
    mask = torch.tensor([[True, False, False, True], [False] * 4, [True] * 4])
    values = torch.tensor([[1, 0, 0, 0], [0, 1, 1, 0], [1, 0, 1, 1]])
    weight = torch.tensor([0.5, 1.0, 0.0])
    for m, v, w in ((None, None, None), (mask, values, weight)):
        log_p_y, p_c = model.posterior(e_class, e_concept, m, v, w)
        y_map, c_map = model.map_decode(e_class, e_concept, m, v, w)
        for b in range(3):
            joint = {}
            for c in itertools.product((0, 1), repeat=4):
                if m is not None and any(m[b, k] and c[k] != v[b, k] for k in range(4)):
                    continue
                for y in range(3):
                    scale = 1.0 if w is None else float(w[b])
                    joint[(y, c)] = float(-scale * e_class[b, y] + model.label_bias[y]
                                          + sum(-e_concept[b, k, c[k]] + model.theta[y, k] * c[k] for k in range(4)))
            top = max(joint.values())
            z = sum(np.exp(s - top) for s in joint.values())
            p_y = [sum(np.exp(s - top) for (y, _), s in joint.items() if y == t) / z for t in range(3)]
            p_k = [sum(np.exp(s - top) for (_, c), s in joint.items() if c[k] == 1) / z for k in range(4)]
            assert np.allclose(log_p_y[b].exp().detach().numpy(), p_y, atol=1e-5)
            assert np.allclose(p_c[b].detach().numpy(), p_k, atol=1e-5)
            best_y, best_c = max(joint, key=joint.get)
            assert int(y_map[b]) == best_y and tuple(c_map[b].tolist()) == best_c


def kaggle_module():
    spec = importlib.util.spec_from_file_location("kaggle_ga_ecbm", REPO_ROOT / "kaggle" / "ga_ecbm.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cub_model_equals_kaggle_code(official):
    """With the default switches the CUB model has the parameters and losses of kaggle/ga_ecbm.py, bit for bit."""
    import torch
    from ga_ecbm.model import GAECBM, ga_losses
    old = kaggle_module()
    args = make_args("cub")
    seed(1)
    old_model = old.GAECBM(args, EMB, 112, HID, 200)
    seed(1)
    new_model = GAECBM(args, EMB, 112, HID, 200)
    old_state, new_state = old_model.state_dict(), new_model.state_dict()
    assert old_state.keys() == new_state.keys()
    assert all(torch.equal(old_state[k], new_state[k]) for k in old_state)
    assert new_model.n_groups == len(old.GROUPS) == 28 and torch.equal(new_model.group_of, old_model.group_of)
    loss_label, loss_concept = losses()
    seed(2)
    images, labels, concepts = batch(args)
    old_model.train()
    new_model.train()
    seed(3)
    old_out = old.ga_losses(old_model, loss_label, loss_concept, images, labels, concepts.clone(), (3, 1, 1))
    seed(3)
    new_out = ga_losses(new_model, loss_label, loss_concept, images, labels, concepts.clone(), (3, 1, 1))
    assert torch.equal(old_out[0], new_out[0]) and torch.equal(old_out[1], new_out[1])
    for name in old_out[2]:
        assert torch.equal(old_out[2][name], new_out[2][name]), name
    assert torch.equal(old_model.gate(torch.arange(29)), new_model.gate(torch.arange(29)))


def test_each_switch_changes_only_its_part(official):
    """Each ablation switch changes only its own part of the loss; the official 3:1:1 part never changes."""
    import torch
    from ga_ecbm.model import GAECBM, GASwitches, ga_losses
    from ga_ecbm.variants import VARIANTS
    args = make_args("cub")
    loss_label, loss_concept = losses()
    seed(4)
    images, labels, concepts = batch(args)
    switch_sets = {name: GASwitches(gate=spec["ga_gate"], loss_post=spec["ga_loss_post"], loss_int=spec["ga_loss_int"],
                                    loss_mono=spec["ga_loss_mono"])
                   for name, spec in VARIANTS.items() if spec["kind"] == "ga"}
    switch_sets["no_mono"] = GASwitches(loss_mono=False)
    out, models = {}, {}
    for name, switches in switch_sets.items():
        seed(5)
        models[name] = GAECBM(args, EMB, 112, HID, 200, switches=switches).train()
        seed(6)
        out[name] = ga_losses(models[name], loss_label, loss_concept, images, labels, concepts.clone())
    ga = out["ga"][2]
    for name, (total, _, parts, _) in out.items():
        for part in ("xy", "xc", "cy"):
            assert torch.equal(parts[part], ga[part]), (name, part)
    base = 3 * ga["xy"] + ga["xc"] + ga["cy"]
    assert torch.allclose(out["ga_base_only"][0], base) and all(
        float(out["ga_base_only"][2][k]) == 0 for k in ("joint", "int", "mono"))
    assert torch.equal(out["ga_unit_gate"][2]["joint"], ga["joint"])
    assert torch.equal(models["ga_unit_gate"].gate(torch.arange(29)), torch.ones(29))
    no_mono = out["no_mono"][2]
    assert torch.equal(no_mono["int"], ga["int"]) and float(no_mono["mono"]) == 0
    assert torch.allclose(out["no_mono"][0], out["ga"][0] - ga["mono"], atol=1e-6)
    out["ga_base_only"][0].backward()                                       # theta is trained by L_cy only
    model = models["ga_base_only"]
    assert model.theta.grad is not None and model.theta.grad.abs().sum() > 0 and model.gate_steps.grad is None
