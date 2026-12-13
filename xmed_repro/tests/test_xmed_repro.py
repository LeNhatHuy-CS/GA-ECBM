"""CPU checks of the reproduction code (about a minute; no training, no download, no GPU).

Usage: python xmed_repro/tests/test_xmed_repro.py --official PATH_TO_CLEAN_CLONE_OF_xmed-lab/ECBM_at_d38c43a
The clone is copied to a temporary folder and patched there; the ResNet-101 backbone is replaced by a tiny linear
layer and Tensor.cuda() by a no-op, so the official model code runs unchanged on small random inputs.

Checks:
 1. patch_official.py applies every edit once, the patched files compile, the overlay is copied;
 2. patched main.py: the per-job JSON overrides configs/<dataset>.json; CUDA_VISIBLE_DEVICES is only a default;
 3. GA-ECBM closed form (posterior, MAP) equals brute-force enumeration of every concept vector;
 4. with the default switches, the new CUB model has the same parameters and losses as cub/ga_ecbm.py (Kaggle code);
 5. each ablation switch changes only its own part of the loss;
 6. official ECBM on CUB writes the concept perturbation into the batch; ECBM_clean_targets does not and changes
    only L_xc; on CelebA (float concepts) both are the same;
 7. the factory returns the official LitModel class for "ecbm"; GALitModel trains on both batch layouts;
 8. prepare_celeba.py output loads with torchvision + the official generate_data; the split does not depend on the
    seed set before it (main.py's reseed then gives each run its own seed); CelebA concepts are float;
 9. score.py: the plans (47 CUB subsets, 64 CelebA), author_run_optim equals the copy in the Kaggle score notebook,
    evaluate() runs for GA and ECBM, the inference-only variants reuse round 1;
10. jobs / run_job / run_stage: unique names, job config, LPT plan; compat shim makes deterministic mode warn-only;
11. compat shim 4: the label loss without the slow lookup equals the official loss and its gradient bit for bit;
12. round 7 ("ga_r7"): each of its four switches does what it says, nothing else changes (round7_switches).
    round 7g ("ga_r7g"): concept NLL summed over groups (CUB 28) instead of concepts; CelebA = ga_r7 (round7g_group_nll);
13. scoring stage on Vast: progress lines of score.py, one console file per task, the output check after the pull
    (mac/check_pull.py), the credit check of mac/budget.py (scoring_stage_bookkeeping);
14. qualitative.py: the four case kinds on a hand-made example, readable concept values (qualitative_case_kinds).
"""
import argparse
import ast
import csv
import importlib.util
import itertools
import json
import os
import random
import runpy
import shutil
import zipfile
import subprocess
import sys
import tempfile
import traceback
from argparse import Namespace
from pathlib import Path

import numpy as np

XMED = Path(__file__).resolve().parents[1]
REPO_ROOT = XMED.parent
EMB, HID = 2048, 8                                   # EMB = emb_size of the official configs
TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def seed(value):
    import torch
    torch.manual_seed(value)
    random.seed(value)
    np.random.seed(value)


def setup(official):
    """Copy + patch the official clone, put it on sys.path, swap the backbone for a tiny one."""
    global WORK, REPO, torch, nn, F
    sys.path.insert(0, str(XMED))
    import patch_official
    WORK = Path(tempfile.mkdtemp(prefix="xmed_repro_test_"))
    REPO = WORK / "ECBM"
    shutil.copytree(official, REPO, symlinks=True)
    diff = patch_official.patch(REPO, reset=True)
    os.environ["ECBM_NUM_WORKERS"] = "0"
    os.environ.pop("GA_GATE_INIT", None)
    sys.path.insert(0, str(REPO))
    import torch as _torch
    import torch.nn as _nn
    import torch.nn.functional as _F
    torch, nn, F = _torch, _nn, _F
    torch.Tensor.cuda = lambda self, *args, **kwargs: self          # cy_augment calls .cuda()
    from compat_run import apply_shims
    apply_shims()
    import networks.EBM as ebm

    class Tiny(nn.Module):                                           # any image size -> EMB features
        def __init__(self):
            super().__init__()
            self.pool = nn.AdaptiveAvgPool2d(8)
            self.fc = nn.Linear(3 * 8 * 8, EMB)

        def forward(self, x):
            return self.fc(self.pool(x).flatten(1))

    ebm.get_model = Tiny
    return diff


def make_args(dataset="cub", **extra):
    values = dict(dataset=dataset, cy_perturb_prob=0.2, cy_permute_prob=0.2, freezebb=False, emb_size=EMB,
                  hid_size=HID, cpt_size=112 if dataset == "cub" else 6, n_classes=200 if dataset == "cub" else 16,
                  learning_rate=0.01, epochs=1, batch_size=8, optim="sgd", weight_decay=4e-5, momentum=0.9,
                  device="cpu", lambda_xy=3, lambda_xc=1, lambda_cy=1)
    values.update(extra)
    return Namespace(**values)


def batch(args, size=10, celeba_layout=False):
    images = torch.randn(size, 3, 8, 8)
    labels = torch.randint(0, args.n_classes, (size,))
    concepts = torch.randint(0, 2, (size, args.cpt_size))
    if celeba_layout:
        return images, (labels, concepts.float())
    return images, labels, concepts


def losses():
    from loss import EBMLoss_concept, EBMLoss_label
    return EBMLoss_label(list(range(200)), device="cpu"), EBMLoss_concept(list(range(112)), device="cpu")


def recorder(model):
    logged = {}
    model.log = lambda name, value, *a, **k: logged.__setitem__(name, float(value))
    return logged


# ------------------------------------------------------------------------------------------------ 1-2 patch, main.py
@test
def patched_files_compile():
    import py_compile
    for name in ("main.py", "data/data_util.py", "data/celeba.py", "data/cub.py", "repro_litmodels.py",
                 "ga_ecbm_xmed.py", "repro_variants.py", "compat_run.py"):
        py_compile.compile(str(REPO / name), doraise=True)
    json.loads((REPO / "configs/celeba_inference.json").read_text())
    text = (REPO / "main.py").read_text()
    assert text.count("# [repro]") == 8, text.count("# [repro]")
    assert (REPO / "REPRO_PATCH.diff").read_text().strip()


@test
def main_reads_job_config():
    job_file = WORK / "job.json"
    job_file.write_text(json.dumps({"random_seed": 123, "epochs": 7, "repro_variant": "ga_unit_gate", "save_top_k": 1}))
    saved = dict(os.environ), list(sys.argv), os.getcwd()
    try:
        os.environ.update(ECBM_JOB_CONFIG=str(job_file), CUDA_VISIBLE_DEVICES="3")
        sys.argv = ["main.py", "--dataset", "cub", "--random_seed", "5"]
        os.chdir(REPO)
        namespace = runpy.run_path("main.py", run_name="repro_test")      # parsing only: the __main__ block is skipped
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    finally:
        os.environ.clear()
        os.environ.update(saved[0])
        sys.argv = saved[1]
        os.chdir(saved[2])
    args = namespace["args"]
    assert (args.random_seed, args.epochs, args.repro_variant, args.save_top_k) == (123, 7, "ga_unit_gate", 1)
    assert args.lambda_xy == 3 and args.batch_size == 64 and args.dataset == "cub"     # rest from configs/cub.json
    assert visible == "3", visible                                    # setdefault: the job's GPU is kept


# ------------------------------------------------------------------------------------------------ 3 closed form
@test
def posterior_and_map_match_brute_force():
    from ga_ecbm_xmed import GAECBM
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


# ------------------------------------------------------------------------------------------------ 4 same as Kaggle code
def old_module():
    spec = importlib.util.spec_from_file_location("kaggle_ga_ecbm", REPO_ROOT / "cub" / "ga_ecbm.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@test
def cub_model_equals_kaggle_code():
    from ga_ecbm_xmed import GAECBM, ga_losses
    old = old_module()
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
    for model, fn in ((old_model, old.ga_losses), (new_model, ga_losses)):
        model.train()
    seed(3)
    old_out = old.ga_losses(old_model, loss_label, loss_concept, images, labels, concepts.clone(), (3, 1, 1))
    seed(3)
    new_out = ga_losses(new_model, loss_label, loss_concept, images, labels, concepts.clone(), (3, 1, 1))
    assert torch.equal(old_out[0], new_out[0]) and torch.equal(old_out[1], new_out[1])
    for name in old_out[2]:
        assert torch.equal(old_out[2][name], new_out[2][name]), name
    assert torch.equal(old_model.gate(torch.arange(29)), new_model.gate(torch.arange(29)))


# ------------------------------------------------------------------------------------------------ 5 ablation switches
@test
def each_switch_changes_only_its_part():
    from ga_ecbm_xmed import GAECBM, GASwitches, ga_losses
    from repro_variants import VARIANTS
    args = make_args("cub")
    loss_label, loss_concept = losses()
    seed(4)
    images, labels, concepts = batch(args)
    out = {}
    models = {}
    for variant, spec in VARIANTS.items():
        if spec["kind"] != "ga":
            continue
        switches = GASwitches(gate=spec["ga_gate"], loss_post=spec["ga_loss_post"], loss_int=spec["ga_loss_int"],
                              loss_mono=spec["ga_loss_mono"])
        seed(5)
        models[variant] = GAECBM(args, EMB, 112, HID, 200, switches=switches).train()
        seed(6)
        out[variant] = ga_losses(models[variant], loss_label, loss_concept, images, labels, concepts.clone())
    ga = out["ga"][2]
    for variant, (total, _, parts, _) in out.items():
        for name in ("xy", "xc", "cy"):                                     # official 3:1:1 part never changes
            assert torch.equal(parts[name], ga[name]), (variant, name)
    base = 3 * ga["xy"] + ga["xc"] + ga["cy"]
    assert torch.allclose(out["ga_base_only"][0], base) and all(
        float(out["ga_base_only"][2][k]) == 0 for k in ("joint", "int", "mono"))
    assert torch.equal(out["ga_unit_gate"][2]["joint"], ga["joint"])
    assert torch.equal(models["ga_unit_gate"].gate(torch.arange(29)), torch.ones(29))
    assert torch.equal(out["ga_fixed_init"][0], out["ga"][0])               # same values at init, only frozen
    assert not models["ga_fixed_init"].gate_steps.requires_grad and models["ga"].gate_steps.requires_grad
    no_mono = out["ga_no_mono"][2]
    assert torch.equal(no_mono["int"], ga["int"]) and float(no_mono["mono"]) == 0
    assert torch.allclose(out["ga_no_mono"][0], out["ga"][0] - ga["mono"], atol=1e-6)
    out["ga_base_only"][0].backward()                                       # theta is trained by L_cy only
    model = models["ga_base_only"]
    assert model.theta.grad is not None and model.theta.grad.abs().sum() > 0 and model.gate_steps.grad is None


@test
def round7_switches():
    """ga_r7: same xy / cy / int / mono as GA-ECBM (the random draws are unchanged); L_xc on clean concepts (CUB);
    concept NLL = sum over concepts of the same values; the concept NLL reaches neither the backbone, nor theta, b_y,
    E_class, only the concept head; the detached-trunk copy has the same values in training mode (dropout)."""
    from ga_ecbm_xmed import GAECBM, GASwitches, ga_losses
    from repro_variants import expand
    args = make_args("cub")
    loss_label, loss_concept = losses()
    seed(4)
    images, labels, concepts = batch(args)
    out, models = {}, {}
    for variant in ("ga", "ga_r7"):
        spec = expand(variant)
        variant_args = make_args("cub", **{k: v for k, v in spec.items() if k.startswith("ga_")})
        seed(5)
        models[variant] = GAECBM(variant_args, EMB, 112, HID, 200).train()
        seed(6)
        out[variant] = ga_losses(models[variant], loss_label, loss_concept, images, labels, concepts.clone())
        if variant == "ga_r7":
            after_r7 = torch.get_rng_state()
        else:
            after_ga = torch.get_rng_state()
    assert models["ga_r7"].switches == GASwitches(concept_nll_sum=True, clean_xc=True, concept_nll_head=True,
                                                  concept_nll_notrunk=True)
    assert torch.equal(after_r7, after_ga), "round 7 changed the random draws"
    ga, r7 = out["ga"][2], out["ga_r7"][2]
    for name in ("xy", "cy", "int", "mono"):
        assert torch.allclose(r7[name], ga[name], atol=1e-6), name
    clean_xc = loss_concept(out["ga"][3][1], out["ga"][3][2])
    assert torch.allclose(r7["xc"], clean_xc, atol=1e-6)
    nll_y = F.nll_loss(out["ga"][3][3], labels)
    assert torch.allclose(r7["joint"] - nll_y, 112 * (ga["joint"] - nll_y), rtol=1e-4), "concept NLL is not the sum"
    # gradient routing of the concept NLL alone
    model = models["ga_r7"]
    seed(7)
    e_class, e_concept, e_nll = model.energies(images, notrunk_copy=True)
    assert torch.equal(e_concept, e_nll), "detached-trunk copy differs (dropout masks)"
    p_head = model.concept_posterior_head_only(e_class, e_nll)
    assert torch.allclose(p_head, model.posterior(e_class, e_concept)[1], atol=1e-6)
    nll = F.binary_cross_entropy(p_head.clamp(1e-6, 1 - 1e-6), concepts.float(), reduction="none").sum(1).mean()
    head = model.energy_model
    trunk = list(model.backbone.parameters())
    concept_head = list(head.xc_fc1.parameters()) + [head.c_embedding] + list(head.classifier_xc.parameters())
    label_side = [model.theta, model.label_bias] + list(head.xy_fc1.parameters()) + [head.y_embedding]
    grads = torch.autograd.grad(nll, trunk + concept_head + label_side, allow_unused=True)
    size = lambda gs: sum(0.0 if g is None else float(g.abs().sum()) for g in gs)
    n_t, n_c = len(trunk), len(concept_head)
    assert size(grads[:n_t]) == 0, "concept NLL reaches the backbone"
    assert size(grads[n_t + n_c:]) == 0, "concept NLL reaches theta / b_y / E_class"
    assert size(grads[n_t:n_t + n_c]) > 0, "concept NLL does not train the concept head"
    # without notrunk the same NLL would reach the backbone (the check above is not vacuous)
    p_plain = model.concept_posterior_head_only(e_class, e_concept)
    nll_plain = F.binary_cross_entropy(p_plain.clamp(1e-6, 1 - 1e-6), concepts.float(), reduction="none").sum(1).mean()
    assert size(torch.autograd.grad(nll_plain, trunk, allow_unused=True)) > 0
    try:
        expand_bad = dict(expand("ga_r7"), ga_concept_nll_head=False)
        GAECBM(make_args("cub", **expand_bad), EMB, 112, HID, 200)
        raise AssertionError("notrunk without head was accepted")
    except AssertionError as error:
        assert "needs concept_nll_head" in str(error), error


@test
def round7g_group_nll():
    """ga_r7g: CUB concept NLL = sum over the 28 groups of the group means (not the sum over 112 concepts); CelebA
    (one concept per group) exactly ga_r7; xy / xc / cy / int / mono and the random draws as in ga_r7."""
    from ga_ecbm_xmed import GAECBM, GASwitches, ga_losses, concept_groups
    from repro_variants import expand
    for dataset, n_c, n_y in (("cub", 112, 200), ("celeba", 6, 16)):
        args = make_args(dataset)
        loss_label, loss_concept = losses()
        if dataset == "celeba":
            from loss import EBMLoss_concept, EBMLoss_label
            loss_label, loss_concept = EBMLoss_label(list(range(16)), device="cpu"), EBMLoss_concept(list(range(6)), device="cpu")
        seed(4)
        images, labels, concepts = batch(args)
        out, models, rng = {}, {}, {}
        for variant in ("ga_r7", "ga_r7g"):
            spec = expand(variant)
            seed(5)
            models[variant] = GAECBM(make_args(dataset, **{k: v for k, v in spec.items() if k.startswith("ga_")}),
                                     EMB, n_c, HID, n_y).train()
            seed(6)
            out[variant] = ga_losses(models[variant], loss_label, loss_concept, images, labels, concepts.clone())
            rng[variant] = torch.get_rng_state()
        assert models["ga_r7g"].switches == GASwitches(concept_nll_group=True, clean_xc=True, concept_nll_head=True,
                                                       concept_nll_notrunk=True)
        assert torch.equal(rng["ga_r7"], rng["ga_r7g"]), "random draws changed"
        a, b = out["ga_r7"][2], out["ga_r7g"][2]
        for name in ("xy", "xc", "cy", "int", "mono"):
            assert torch.allclose(a[name], b[name], atol=1e-6), (dataset, name)
        nll_y = F.nll_loss(out["ga_r7"][3][3], labels)
        sum_c, grp = a["joint"] - nll_y, b["joint"] - nll_y
        if dataset == "celeba":
            assert torch.allclose(sum_c, grp, atol=1e-6), "CelebA: group NLL differs from the sum"
        else:
            # recompute the group form by hand from the same posterior
            model = models["ga_r7g"]
            seed(7)
            e_class, e_concept, e_nll = model.energies(images, notrunk_copy=True)
            p = model.concept_posterior_head_only(e_class, e_nll).clamp(1e-6, 1 - 1e-6)
            per = F.binary_cross_entropy(p, concepts.float(), reduction="none")
            groups = concept_groups("cub", 112)
            assert len(groups) == 28
            by_hand = torch.stack([per[:, g].mean(1) for g in groups], 1).sum(1).mean()
            assert torch.allclose((per * model.group_weight).sum(1).mean(), by_hand, atol=1e-6)
            ratio = float(sum_c / grp)
            assert 1.5 < ratio < 112, ratio          # smaller than the 112-concept sum, larger than a single group
    try:
        GAECBM(make_args("cub", **dict(expand("ga_r7g"), ga_concept_nll_sum=True)), EMB, 112, HID, 200)
        raise AssertionError("sum and group together were accepted")
    except AssertionError as error:
        assert "exclusive" in str(error), error


# ------------------------------------------------------------------------------------------------ 6 clean targets
@test
def clean_targets_fix_cub_and_are_a_no_op_on_celeba():
    from LitModel import LitModel
    from repro_litmodels import CleanTargetLitModel
    from loss import EBMLoss_concept
    for dataset in ("cub", "celeba"):
        args = make_args(dataset)
        seed(7)
        data = batch(args, celeba_layout=dataset == "celeba")
        concepts = data[1][1] if dataset == "celeba" else data[2]
        logged, mutated = {}, {}
        for cls in (LitModel, CleanTargetLitModel):
            seed(8)
            model = cls(str(WORK), args)
            model.train()
            logged[cls] = recorder(model)
            copy = concepts.clone()
            step_batch = (data[0], (data[1][0], copy)) if dataset == "celeba" else (data[0], data[1], copy)
            seed(9)
            model.training_step(step_batch, 0)
            mutated[cls] = not torch.equal(copy, concepts)
        official, clean = logged[LitModel], logged[CleanTargetLitModel]
        assert official["epoch_loss_cy"] == clean["epoch_loss_cy"] and official["epoch_loss_xy"] == clean["epoch_loss_xy"]
        assert not mutated[CleanTargetLitModel]
        if dataset == "cub":
            assert mutated[LitModel], "official CUB code should perturb the batch concepts in place"
            assert official["epoch_loss_c"] != clean["epoch_loss_c"]
            seed(8)
            model = CleanTargetLitModel(str(WORK), args).train()
            seed(9)
            _, _, e_concept = model.network(data[0], concepts.clone(), True, use_cy=False)  # same dropout draws
            expected = float(EBMLoss_concept(list(range(112)), "cpu")(e_concept, concepts))
            assert abs(clean["epoch_loss_c"] - expected) < 1e-5
        else:
            assert not mutated[LitModel] and official == clean, "CelebA: clean targets must equal official ECBM"


# ------------------------------------------------------------------------------------------------ 7 factory
@test
def factory_and_ga_litmodel():
    from LitModel import LitModel
    from repro_litmodels import CleanTargetLitModel, GALitModel, build_litmodel
    from repro_variants import VARIANTS
    for variant, spec in VARIANTS.items():
        args = make_args("cub", repro_variant=variant)
        model = build_litmodel(str(WORK), args)
        expected = {"ecbm": LitModel, "ecbm_clean_targets": CleanTargetLitModel}.get(variant, GALitModel)
        assert type(model) is expected, (variant, type(model))
        if spec["kind"] == "ga":
            s = model.network.switches
            assert (s.gate, s.loss_post, s.loss_int, s.loss_mono) == (
                spec["ga_gate"], spec["ga_loss_post"], spec["ga_loss_int"], spec["ga_loss_mono"]), variant
    for dataset in ("cub", "celeba"):
        args = make_args(dataset, repro_variant="ga")
        model = build_litmodel(str(WORK), args)
        assert model.network.gate_init == {"cub": -3.1, "celeba": -1.4}[dataset]
        assert model.network.n_groups == {"cub": 28, "celeba": 6}[dataset]
        logged = recorder(model)
        loss = model.training_step(batch(args, celeba_layout=dataset == "celeba"), 0)
        assert torch.isfinite(loss) and "gate_w_6" in logged if dataset == "celeba" else torch.isfinite(loss)
        model.validation_step(batch(args, celeba_layout=dataset == "celeba"), 0)
    try:
        build_litmodel(str(WORK), make_args("cub", repro_variant="nope"))
        raise AssertionError("unknown variant accepted")
    except KeyError:
        pass


# ------------------------------------------------------------------------------------------------ 8 CelebA folder
def fake_kaggle_celeba(root, n=600):
    from PIL import Image
    from prepare_celeba import ATTRIBUTES
    rng = np.random.default_rng(0)
    images = root / "img_align_celeba" / "img_align_celeba"
    images.mkdir(parents=True)
    names = [f"{i:06d}.jpg" for i in range(1, n + 1)]
    for name in names:
        Image.new("RGB", (8, 8), tuple(int(v) for v in rng.integers(0, 255, 3))).save(images / name)
    tables = {"list_attr_celeba.csv": (["image_id", *ATTRIBUTES], lambda: rng.choice(["-1", "1"], 40).tolist()),
              "list_eval_partition.csv": (["image_id", "partition"], lambda: [str(rng.integers(0, 3))]),
              "list_bbox_celeba.csv": (["image_id", "x_1", "y_1", "width", "height"],
                                       lambda: [str(v) for v in rng.integers(0, 200, 4)]),
              "list_landmarks_align_celeba.csv": (["image_id", *[f"p{i}" for i in range(10)]],
                                                  lambda: [str(v) for v in rng.integers(0, 200, 10)])}
    for file, (header, row) in tables.items():
        with open(root / file, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows([name, *row()] for name in names)
    return n


@test
def celeba_folder_split_and_dtype():
    from prepare_celeba import prepare
    import prepare_celeba
    source, out = WORK / "kaggle_celeba", WORK / "data" / "celeba_root"
    n = fake_kaggle_celeba(source)
    report = prepare(source, out, REPO, limit_check=n)
    images = out / "celeba" / "img_align_celeba"
    assert report["md5_ok"] is False and "placeholder" in report["identity"] and report["n_listed"] == n
    assert report["n_images"] == n // 12 == len(list(images.iterdir())), "only the officially drawn 1/12 is kept"
    assert report["split"] == {"train": 35, "val": 5, "test": 10}
    prepare_celeba.check(out, REPO, limit_check=n)
    archive = WORK / "celeba-dataset.zip"                               # same result from the zip, as on the Mac
    with zipfile.ZipFile(archive, "w") as handle:
        for path in sorted(source.rglob("*")):
            if path.is_file():
                handle.write(path, path.relative_to(source))
    from_zip = WORK / "data" / "celeba_from_zip"
    prepare(archive, from_zip, REPO, limit_check=n)
    assert (from_zip / "celeba" / "images_used.txt").read_text() == (out / "celeba" / "images_used.txt").read_text()
    kept = sorted((from_zip / "celeba" / "img_align_celeba").iterdir())    # a damaged copy must stop the check
    for target, damage, expected in ((kept[0], Path.unlink, "missing"), (kept[1], lambda t: t.write_bytes(b"x"), "sizes")):
        saved = target.read_bytes()
        damage(target)
        try:
            prepare_celeba.check(from_zip, REPO, limit_check=n)
            failed = None
        except AssertionError as error:
            failed = str(error)
        target.write_bytes(saved)
        assert failed and expected in failed, (expected, failed)
    prepare_celeba.check(from_zip, REPO, limit_check=n)
    os.environ["CELEBA_SKIP_MD5"] = "1"
    from compat_run import apply_shims
    apply_shims()
    from data.celeba import generate_data
    from pytorch_lightning import seed_everything
    splits = []
    for run_seed in (1, 2):
        seed_everything(run_seed)
        train_dl, val_dl, test_dl, _ = generate_data(str(out))
        base = train_dl.dataset.dataset.indices                         # Subset(random_split) of Subset(subsample)
        splits.append([sorted(base[i] for i in dl.dataset.indices) for dl in (train_dl, val_dl, test_dl)])
    assert splits[0] == splits[1], "the CelebA split must not depend on the run seed"
    assert [len(s) for s in splits[0]] == [35, 5, 10], [len(s) for s in splits[0]]   # official: val 10 %, test 20 %
    x, (y, c) = next(iter(val_dl))
    assert x.shape[1:] == (3, 64, 64) and c.dtype == torch.float32 and c.shape[1] == 6 and y.dtype == torch.int64
    from networks.EBM import EBM_GL
    head = EBM_GL(make_args("celeba"), num_classes=16, input_size=EMB, hid_size=HID, cpt_size=6)
    before = c.clone()
    head.cy_augment(c.unsqueeze(-1), 0.2, 0.2)
    assert torch.equal(c, before), "float CelebA concepts must not be modified in place"


@test
def score_end_to_end_on_fake_celeba():
    """score.py on the fake CelebA folder with untrained weights saved as a Lightning checkpoint, then collect/status."""
    import jobs
    import score
    from ga_ecbm_xmed import GAECBM
    from networks.EBM import ECBM
    reports = {}
    for name in ("smoke_cel_ga", "smoke_cel_ecbm"):
        job = jobs.get(name)
        args = score.model_args(REPO, job)
        seed(12)
        model = (GAECBM if job.kind == "ga" else ECBM)(args, args.emb_size, args.cpt_size, args.hid_size, args.n_classes)
        exp = WORK / "runs" / name / "exp"
        exp.mkdir(parents=True)
        torch.save({"state_dict": {f"network.{k}": v for k, v in model.state_dict().items()}, "epoch": 1},
                   exp / "last.ckpt")
        reports[name] = score.score(job, WORK, limit=job.score_limit, log=lambda message: None)
        assert score.scored(job, WORK)
        assert set(reports[name]["variants"]) == set(job.variants_to_score)
        assert reports[name]["n_cases"] == 5 and reports[name]["checkpoint_epochs"] == 2
        for variant in job.variants_to_score:
            cases = np.load(WORK / "runs" / name / f"cases_val_{variant}.npz")
            assert cases["pred_y"].shape == (64, 5) and cases["pred_c"].shape == (64, 5, 1)
    assert reports["smoke_cel_ecbm"]["inference_chunk"] == 512 and len(reports["smoke_cel_ga"]["gate"]) == 7

    # energies_<split>.npz (GA only): the posterior recomputed from the saved arrays gives the scored predictions
    assert not (WORK / "runs" / "smoke_cel_ecbm" / "energies_val.npz").exists()
    saved = np.load(WORK / "runs" / "smoke_cel_ga" / "energies_val.npz")
    cases = np.load(WORK / "runs" / "smoke_cel_ga" / "cases_val_posterior.npz")
    n = int(saved["n_concepts"])
    values = np.unpackbits(saved["concepts"], axis=1)[:, :n]
    groups, plan = json.loads(str(saved["groups"])), json.loads(str(cases["subsets"]))
    t1 = -saved["e_concept"][..., 1][:, None, :].astype(np.float64) + saved["theta"][None]
    t0 = np.broadcast_to(-saved["e_concept"][..., 0][:, None, :].astype(np.float64), t1.shape)
    labels = saved["labels"].astype(int)
    for j, verified in enumerate(plan):
        per_concept = np.logaddexp(t0, t1)
        index = [i for g in verified for i in groups[g]]
        if index:
            observed = np.where(values[:, None, :] == 1, t1, t0)
            per_concept[..., index] = observed[..., index]
        logit = -saved["gate"][len(verified)] * saved["e_class"] + saved["label_bias"][None] + per_concept.sum(-1)
        p = np.exp(logit - logit.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        assert (p.argmax(1) == cases["pred_y"][j]).all(), j
        assert np.abs(p[np.arange(len(labels)), labels] - cases["p_true"][j].astype(np.float64)).max() < 2e-3, j

    # qualitative.py: same posterior per case; the log-odds split (image + b_y + groups) adds up to the logit gap
    import qualitative
    scores = qualitative.GAScores(WORK / "runs" / "smoke_cel_ga" / "energies_val.npz")
    ga_cases = qualitative.load_cases(WORK / "runs" / "smoke_cel_ga" / "cases_val_posterior.npz")
    assert ga_cases["subsets"] == [tuple(g) for g in plan] and (ga_cases["labels"] == labels).all()
    classes, names, _, _ = qualitative.generic_names(scores.e_class.shape[1], n)
    for j, verified in enumerate(ga_cases["subsets"]):
        for i in range(len(labels)):
            p = scores.probabilities(i, verified)
            assert int(p.argmax()) == ga_cases["pred_y"][j, i] and abs(p[labels[i]] - ga_cases["p_true"][j, i]) < 2e-3
            text, a, b, image, bias, terms = qualitative.explain(scores, i, verified, classes, names)
            assert a == p.argmax() and abs(image + bias + terms.sum() - np.log(p[a] / p[b])) < 1e-8, (i, j)
    assert "(verified," in qualitative.explain(scores, 0, ga_cases["subsets"][-1], classes, names)[0] or \
        all(abs(t) <= 0.05 for t in qualitative.explain(scores, 0, ga_cases["subsets"][-1], classes, names)[5])
    # the guard is checked with the flag unset: start.sh runs these checks with ALLOW_TEST_SCORING=1 on a test stage
    saved = os.environ.pop("ALLOW_TEST_SCORING", None)
    try:
        score.score(jobs.get("smoke_cel_ga"), WORK, splits=("test",), log=lambda message: None)
        raise AssertionError("test split scored without ALLOW_TEST_SCORING")
    except SystemExit:
        pass
    finally:
        if saved is not None:
            os.environ["ALLOW_TEST_SCORING"] = saved
    pulled = WORK / "pulled"                                           # as after mac/pull.sh, without the limit
    for name, job_name, variant in (("smoke_cel_ga", "cel_ga_s42", "ga"), ("smoke_cel_ecbm", "cel_ecbm_s42", "ecbm")):
        report = dict(reports[name], job=job_name, variant=variant, seed=42, limit=None)
        (pulled / job_name).mkdir(parents=True)
        (pulled / job_name / "score_val.json").write_text(json.dumps(report))
    out = subprocess.run([sys.executable, str(XMED / "collect.py"), "--runs", str(pulled)], capture_output=True,
                         text=True)
    assert out.returncode == 0 and "Reproduction gate" in out.stdout and "paired by seed" in out.stdout, out.stderr
    out = subprocess.run([sys.executable, str(XMED / "status.py"), "--work", str(WORK)], capture_output=True, text=True)
    assert out.returncode == 0 and "smoke_cel_ga" in out.stdout, out.stderr

    # --separate (score_stage.py): one file per variant, same numbers as the merged file
    ecbm_job = jobs.get("smoke_cel_ecbm")
    single = score.score(ecbm_job, WORK, variants=["keep_image"], limit=ecbm_job.score_limit,
                         log=lambda message: None, separate=True)
    separate_file = WORK / "runs" / "smoke_cel_ecbm" / "score_val_keep_image.json"
    assert separate_file.exists() and list(json.loads(separate_file.read_text())["variants"]) == ["keep_image"]
    assert single["variants"]["keep_image"]["intervention_auc"] == \
        reports["smoke_cel_ecbm"]["variants"]["keep_image"]["intervention_auc"]
    assert not score.scored_variant(ecbm_job, WORK, "val", "keep_image")      # limited scoring does not count

    # collect.py: per-variant files are read, and the stage-3 section compares ECBM_clean_targets / ablations
    staged = WORK / "staged"
    base = reports["smoke_cel_ecbm"]["variants"]["official"]
    for job_name, variant, scoring, shift in (("cub_ecbm_s42", "ecbm", "official", 0.0),
                                              ("cub_ecbm_clean_targets_s42", "ecbm_clean_targets", "official", 0.015),
                                              ("cub_ga_s42", "ga", "posterior", 0.05),
                                              ("cub_ga_unit_gate_s42", "ga_unit_gate", "posterior", 0.025),
                                              ("cub_ga_base_only_s42", "ga_base_only", "posterior", 0.01)):
        result = json.loads(json.dumps(base))
        result["intervention_auc"] = base["intervention_auc"] + shift
        (staged / job_name).mkdir(parents=True)
        (staged / job_name / f"score_val_{scoring}.json").write_text(json.dumps(
            {"job": job_name, "dataset": "cub", "variant": variant, "seed": 42, "checkpoint_epochs": 300,
             "limit": None, "variants": {scoring: result}}))
    out = subprocess.run([sys.executable, str(XMED / "collect.py"), "--runs", str(staged)], capture_output=True,
                         text=True)
    assert out.returncode == 0, out.stderr
    assert "-> BETTER (int_auc)" in out.stdout, out.stdout                     # +0.015 >= 0.01
    assert "c. gate" in out.stdout and "(close to the threshold" in out.stdout, out.stdout   # +0.025
    assert "c. structure" in out.stdout and "c. added losses" in out.stdout, out.stdout

    # bench_speed.py on the fake folder (CPU): one row per k, ECBM reports its optimisation steps
    import bench_speed
    for name in ("smoke_cel_ga", "smoke_cel_ecbm"):
        timing = bench_speed.bench(jobs.get(name), WORK, cases=5, log=lambda message: None)
        assert [row["k"] for row in timing["per_k"]] == list(range(7)) and timing["backbone_ms_per_image"] > 0
        assert ("steps_mean" in timing["per_k"][1]) == (name == "smoke_cel_ecbm")
        assert (WORK / "runs" / name / "bench_speed.json").exists()


# ------------------------------------------------------------------------------------------------ 9 scoring
def notebook_author_run_optim(n_concepts, n_classes):
    notebook = REPO_ROOT / "cub/notebooks/seed42/ga_ecbm_cub_score_kaggle.ipynb"
    for cell in json.loads(notebook.read_text())["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "author_run_optim":
                from utils import EarlyStopping
                namespace = {"torch": torch, "nn": nn, "F": F, "EarlyStopping": EarlyStopping,
                             "N_CONCEPTS": n_concepts, "N_CLASSES": n_classes, "DEVICE": torch.device("cpu")}
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(notebook), "exec"), namespace)
                return namespace["author_run_optim"]
    raise AssertionError("author_run_optim not found in the score notebook")


@test
def scoring_protocol():
    import score
    from ga_ecbm_xmed import GAECBM
    from networks.EBM import ECBM
    cub_plan, cel_plan = score.intervention_plan("cub", 28), score.intervention_plan("celeba", 6)
    assert len(cub_plan) == 47 and cub_plan[0] == (0.0, []) and cub_plan[-1] == (1.0, list(range(28)))
    assert len(cel_plan) == 64 and len({tuple(g) for _, g in cel_plan}) == 64
    args = make_args("celeba")
    seed(10)
    ecbm = ECBM(args, EMB, 6, HID, 16).eval()
    head = ecbm.energy_model
    features = torch.randn(12, EMB)
    reference = notebook_author_run_optim(6, 16)
    for lambdas, logits in ((score.ROUND1, None), (score.ROUND2["official"], torch.randn(12, 6, 2))):
        mine = score.author_run_optim(head, features, lambdas, logits)
        theirs = reference(head, features, lambdas, logits)
        assert all(torch.equal(a, b) for a, b in zip(mine[:3], theirs[:3])) and mine[3] == theirs[3]
    labels, concepts = torch.randint(0, 16, (12,)), torch.randint(0, 2, (12, 6))
    group_of = torch.arange(6)
    first_round = []
    for name in ("official", "keep_image"):
        predict = score.ecbm_predictor(head, features, concepts, "cpu", 8, score.ROUND2[name], first_round)
        result, cases = score.evaluate(predict, cel_plan, group_of, labels, concepts)
        assert len(first_round) == 2                                   # two chunks of 8 and 4, run once
        assert len(result["curve"]) == 7 and 0 <= result["intervention_auc"] <= 1
        assert cases["pred_y"].shape == (64, 12) and cases["pred_c"].shape == (64, 12, 1)
    seed(11)
    ga = GAECBM(args, EMB, 6, HID, 16).eval()
    energies = (torch.randn(12, 16), torch.randn(12, 6, 2))
    for decode, use_gate in score.GA_DECODERS.values():
        lines = []
        result, _ = score.evaluate(score.ga_predictor(ga, energies, concepts, "cpu", decode, use_gate), cel_plan,
                                   group_of, labels, concepts, progress=lines.append, every=0.0)
        all_verified = result["curve"][-1]
        assert all_verified["concept_accuracy"] == 1.0 and all_verified["subsets"] == 1
        assert all_verified["concept_f1_macro"] == 1.0 and 0 <= result["unintervened"]["class_f1_macro"] <= 1
        # progress: one line before each subset after the first, counting the finished ones
        assert len(lines) == 63 and lines[0].startswith("1/64 subsets done") and lines[-1].startswith("63/64 "), lines[:2]
        assert "min left" in lines[0]


@test
def macro_f1_matches_sklearn_and_cases_file():
    from sklearn.metrics import f1_score
    import macro_f1
    rng = np.random.default_rng(0)
    labels, pred = rng.integers(0, 20, 300), rng.integers(0, 25, 300)      # some predicted classes are never true
    expected = f1_score(labels, pred, labels=np.unique(labels), average="macro", zero_division=0)
    assert abs(macro_f1.class_f1_macro(labels, pred) - expected) < 1e-12
    concepts, pred_c = rng.integers(0, 2, (300, 6)), rng.integers(0, 2, (300, 6))
    expected = np.mean([f1_score(concepts[:, j], pred_c[:, j], average="macro") for j in range(6)])
    assert abs(macro_f1.concept_f1_macro(concepts, pred_c) - expected) < 1e-12
    path = WORK / "cases_val_fake.npz"                                      # layout written by score.py
    np.savez_compressed(path, labels=labels.astype(np.int16), concepts=np.packbits(concepts.astype(np.uint8), axis=1),
                        n_concepts=6, ratios=np.array([0.0, 1.0]), pred_y=np.stack([pred, labels]).astype(np.int16),
                        pred_c=np.stack([np.packbits(pred_c.astype(np.uint8), axis=1)] * 2))
    assert macro_f1.from_cases(path) == (macro_f1.class_f1_macro(labels, pred), macro_f1.concept_f1_macro(concepts, pred_c))


@test
def scoring_stage_bookkeeping():
    """Vast scoring stage: one console file per task, every output listed and checked after the pull, budget check."""
    import contextlib
    import io
    import jobs
    import score_stage
    tasks = jobs.score_tasks("test")
    names = [score_stage.out_file(Path("/w/runs"), t, "test").name for t in tasks if t.job.name == "cub_ecbm_s42"]
    assert sorted(names) == ["score_test_bench.out", "score_test_keep_image.out", "score_test_official.out"], names
    outputs = jobs.score_outputs("test")
    assert set(outputs) == set(jobs.TRAINED)
    assert outputs["cub_ecbm_s123"] == ["score_test_official.json", "cases_test_official.npz",
                                        "score_test_keep_image.json", "cases_test_keep_image.npz"]
    assert "energies_test.npz" in outputs["cel_ga_unit_gate_s42"] and "bench_speed.json" in outputs["cel_ga_s42"]
    # a complete pull passes; a missing file, a limited scoring or a broken npz is reported as MISSING (exit 1)
    pulled = WORK / "pulled_scoring_stage"
    for job, files in outputs.items():
        (pulled / job).mkdir(parents=True)
        for name in files:
            if name.endswith(".npz"):
                np.savez_compressed(pulled / job / name, x=np.zeros(1))
            else:
                variant = name[len("score_test_"):-len(".json")]
                (pulled / job / name).write_text(json.dumps({"limit": None, "variants": {variant: {}}}))
    (pulled / "score_test_summary.json").write_text(json.dumps({"a": {"status": "done"}}))
    check = lambda *extra: subprocess.run([sys.executable, str(XMED / "mac" / "check_pull.py"), *extra],
                                          capture_output=True, text=True)
    out = check("test", str(pulled))
    assert out.returncode == 0 and "MISSING" not in out.stdout, out.stdout + out.stderr
    total = sum(len(files) for files in outputs.values())
    assert f"{total}/{total} output files complete" in out.stdout, out.stdout
    (pulled / "cub_ga_s42" / "energies_test.npz").unlink()
    (pulled / "cub_ecbm_s42" / "score_test_official.json").write_text(json.dumps({"limit": 64, "variants": {"official": {}}}))
    (pulled / "cel_ecbm_s42" / "cases_test_keep_image.npz").write_text("cut off")
    (pulled / "score_test_summary.json").write_text(json.dumps({"cub_ga_s42:posterior+map+gate_off": {"status": "failed"}}))
    out = check("test", str(pulled))
    assert out.returncode == 1 and out.stdout.count("MISSING") == 3, out.stdout
    assert "MISSING cub_ga_s42/energies_test.npz: not there" in out.stdout
    assert "first 64 cases only" in out.stdout and "not a readable npz" in out.stdout
    assert "failed tasks in score_test_summary.json: cub_ga_s42" in out.stdout
    out = check("3b", str(pulled))                                    # training stages: pull.sh checks them
    assert out.returncode == 0 and out.stdout == "", out.stdout
    # budget: the upper estimate (one task per GPU) against the budget and the Vast credit; PER_GPU only informs
    os.environ["LEDGER"] = str(WORK / "ledger.json")                  # empty ledger, nothing written by check
    sys.path.insert(0, str(XMED / "mac"))
    import budget
    budget.LEDGER = WORK / "ledger.json"
    upper = budget.makespan("test", 2) + jobs.SETUP_HOURS
    assert budget.makespan("test", 2, per_gpu=2) < budget.makespan("test", 2) <= budget.makespan("test", 1)
    for credit_now, expected in ((None, 0), (upper * 0.456 + 0.01, 0), (upper * 0.456 - 0.01, 1)):
        with contextlib.redirect_stdout(io.StringIO()) as text:
            assert budget.check("test", 0.456, 2, credit_now) == expected, (credit_now, text.getvalue())
    assert "LOW CREDIT" in text.getvalue()
    os.environ["ALLOW_LOW_CREDIT"] = "1"
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            assert budget.check("test", 0.456, 2, 1.0) == 0
    finally:
        del os.environ["ALLOW_LOW_CREDIT"]
    assert not (WORK / "ledger.json").exists()


@test
def qualitative_case_kinds():
    """select(): one case of each kind A-D on a hand-made example (4 cases, groups {0} and {1}, subsets (), (0,),
    (0, 1)); group_value() names the value of a single-concept group."""
    import qualitative
    y = np.array([0, 1, 2, 3])
    truth = np.array([[1, 0], [1, 1], [0, 0], [1, 0]])
    subsets = [(), (0,), (0, 1)]
    ga_pred_c = np.stack([np.array([[1, 0], [0, 1], [0, 0], [1, 0]])] * 3)   # case 1: GA had group 0 wrong
    ga = {"labels": y, "concepts": truth, "subsets": subsets, "pred_c": ga_pred_c,
          "pred_y": np.array([[0, 9, 2, 9], [0, 1, 2, 9], [0, 1, 7, 8]]),
          "p_true": np.array([[.9, .1, .8, .2], [.9, .7, .8, .1], [.9, .7, .3, .05]])}
    ecbm = {"labels": y, "concepts": truth, "subsets": subsets, "pred_c": np.stack([truth] * 3),
            "pred_y": np.array([[0, 9, 2, 3], [5, 9, 2, 3], [5, 9, 2, 3]]),
            "p_true": np.array([[.8, .1, .8, .6], [.2, .1, .8, .6], [.2, .1, .8, .6]])}
    picked, counts = qualitative.select(ga, ecbm, 3, ecbm["pred_c"][0])
    assert picked == {"A": [(0, 1)], "B": [(1, 1)], "C": [(2, 2)], "D": [(3, 2)]}, picked
    assert counts == {"A": 1, "B": 1, "C": 1, "D": 1}, counts
    # kind A needs the verified groups to be right in ECBM's own prediction already
    wrong_before = ecbm["pred_c"][0].copy()
    wrong_before[0, 0] = 0
    assert qualitative.select(ga, ecbm, 3, wrong_before)[0]["A"] == []
    names = ["has_eye_color::black", "has_bill_shape::dagger", "has_bill_shape::hooked", "Smiling"]
    assert qualitative.group_value(names, [0], [1, 0, 0, 0]) == "black"
    assert qualitative.group_value(names, [0], [0, 0, 0, 0]) == "not black"
    assert qualitative.group_value(names, [1, 2], [0, 1, 1, 0]) == "dagger/hooked"
    assert qualitative.group_value(names, [1, 2], [0, 0, 0, 0]) == "none"
    assert qualitative.group_value(names, [3], [0, 0, 0, 1]) == "yes"
    assert qualitative.group_name(names, [1, 2]) == "has_bill_shape"


# ------------------------------------------------------------------------------------------------ 10 jobs, compat
@test
def jobs_config_and_plan():
    import jobs
    import run_job
    import run_stage
    names = [j.name for stage in jobs.STAGES.values() for j in stage]
    assert len(names) == len(set(names))
    assert not any(j.dataset == "celeba" and j.variant == "ecbm_clean_targets" for j in jobs.ALL.values())
    job = jobs.get("cub_ga_s123")
    config = run_job.job_config(job, 300, WORK / "nothing")
    assert (config["random_seed"], config["epochs"], config["repro_variant"], config["resume_from_checkpoint"]) == (
        123, 300, "ga", None)
    plan, makespan = run_stage.lpt_plan(jobs.STAGES["2"], 4)
    assert len(plan) == 8 and makespan < sum(j.est_hours for j in jobs.STAGES["2"])
    # stage 3a on 2 GPUs: ECBM_clean_targets alone on one GPU, the 8 CelebA jobs on the other, about 7.1 h
    plan, makespan = run_stage.lpt_plan(jobs.STAGES["3a"], jobs.STAGE_GPUS["3a"])
    assert len(plan) == 9 and makespan < 7.2, makespan
    assert {gpu for job, gpu, _, _ in plan if job.dataset == "celeba"} == {1}
    assert {(j.dataset, j.variant) for j in jobs.STAGES["3b"]} == {("cub", "ecbm"), ("cub", "ga_unit_gate"),
                                                                   ("cub", "ga_base_only")}
    # stage 3c: the two CUB ablations at seeds 123 / 2026, one job per GPU on the default 4 GPUs, about 4.9 h
    assert sorted(j.name for j in jobs.STAGES["3c"]) == ["cub_ga_base_only_s123", "cub_ga_base_only_s2026",
                                                         "cub_ga_unit_gate_s123", "cub_ga_unit_gate_s2026"]
    assert "3c" not in jobs.STAGE_GPUS and set(jobs.STAGES["3c"]) <= {jobs.get(n) for n in jobs.TRAINED}
    plan, makespan = run_stage.lpt_plan(jobs.STAGES["3c"], 4)
    assert len({gpu for _, gpu, _, _ in plan}) == 4 and makespan < 5.0, makespan
    smoke = jobs.get("smoke_cub_ga")
    assert smoke.epochs == (2, 3)
    # scoring stage "test": ECBM one task per variant, GA one task for all its variants, the bench jobs timed
    import score_stage
    tasks = jobs.score_tasks("test")
    ecbm_tasks = [t for t in tasks if t.job.kind == "ecbm" and t.variants != ("bench",)]
    assert all(len(t.variants) == 1 for t in ecbm_tasks)
    assert {t.job.name for t in tasks if t.variants == ("bench",)} == set(jobs.SCORE_STAGES["test"]["bench"])
    assert {t.job.name for t in tasks if t.variants != ("bench",)} == set(jobs.TRAINED)
    assert jobs.SCORE_STAGES["test"]["split"] == "test" and jobs.STAGE_GPUS["test"] == 2
    plan, makespan = score_stage.lpt_slots(tasks, 4)
    assert len(plan) == len(tasks) and makespan >= max(t.hours for t in tasks)
    command = score_stage.command(ecbm_tasks[0], Path("/w"), "test")
    assert "--separate" in command and command[command.index("--splits") + 1] == "test"


@test
def label_loss_shim_equals_official():
    """Shim 4: the label loss with the label as index gives the official values and gradients, bit for bit."""
    import loss
    assert loss.EBMLoss_label.forward._repro_direct_index
    official = loss.EBMLoss_label.forward._official
    for bs, n, dtype in ((512, 256, torch.int64), (64, 200, torch.int64), (7, 5, torch.float32), (1, 3, torch.int32)):
        criterion = loss.EBMLoss_label(list(range(n)), device="cpu")
        seed(bs + n)
        energy = torch.randn(bs, n, dtype=torch.float64 if bs == 7 else torch.float32)
        gt = torch.randint(0, n, (bs,)).to(dtype)
        values, grads = [], []
        for forward in (official, loss.EBMLoss_label.forward):
            e = energy.clone().requires_grad_(True)
            value = forward(criterion, e, gt)
            value.backward()
            values.append(value.detach())
            grads.append(e.grad)
        assert torch.equal(values[0], values[1]) and torch.equal(grads[0], grads[1]), (bs, n, dtype)
    criterion = loss.EBMLoss_label(list(range(4)), device="cpu")              # a label outside class_list: as official
    for bad in (torch.tensor([0, 4]), torch.tensor([0.5, 1.0])):
        try:
            criterion(torch.randn(2, 4), bad)
            raised = False
        except ValueError:
            raised = True
        assert raised, bad
    shuffled = loss.EBMLoss_label([2, 0, 1], device="cpu")                     # not range(n): the official lookup
    energy, gt = torch.randn(3, 3), torch.tensor([0, 1, 2])
    assert torch.equal(shuffled(energy, gt), official(shuffled, energy, gt))


@test
def deterministic_mode_is_warn_only():
    torch.use_deterministic_algorithms(True)
    assert torch.are_deterministic_algorithms_enabled() and torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    assert not torch.are_deterministic_algorithms_enabled()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--official", required=True, help="clean clone of xmed-lab/ECBM at d38c43a")
    parser.add_argument("--keep", action="store_true", help="keep the temporary folder")
    parser.add_argument("--skip", nargs="*", default=[],
                        help="checks to skip (Kaggle: scoring_protocol needs the Kaggle score notebook of cub/)")
    options = parser.parse_args()
    import warnings
    warnings.filterwarnings("ignore")
    setup(Path(options.official).resolve())
    failed = 0
    unknown = set(options.skip) - {fn.__name__ for fn in TESTS}
    assert not unknown, f"unknown checks: {sorted(unknown)}"
    for fn in TESTS:
        if fn.__name__ in options.skip:
            print(f"SKIP  {fn.__name__}")
            continue
        try:
            fn()
            print(f"OK    {fn.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL  {fn.__name__}")
            traceback.print_exc()
    if not options.keep:
        shutil.rmtree(WORK, ignore_errors=True)
    ran = len(TESTS) - len(options.skip)
    print(f"{ran - failed}/{ran} checks passed" + (f" ({len(options.skip)} skipped)" if options.skip else ""))
    sys.exit(1 if failed else 0)
