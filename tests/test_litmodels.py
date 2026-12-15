"""LightningModules: the factory, GALitModel on both batch layouts, ECBM clean targets."""
import pytest

from helpers import batch, make_args, recorder, seed


def test_clean_targets_fix_cub_and_are_a_no_op_on_celeba(official):
    """Official ECBM on CUB writes the concept perturbation into the batch; ECBM clean targets does not and changes only
    L_xc; on CelebA (float concepts) both are the same."""
    import torch
    from LitModel import LitModel
    from loss import EBMLoss_concept
    from ga_ecbm.litmodels import CleanTargetLitModel
    for dataset in ("cub", "celeba"):
        args = make_args(dataset)
        seed(7)
        data = batch(args, celeba_layout=dataset == "celeba")
        concepts = data[1][1] if dataset == "celeba" else data[2]
        logged, mutated = {}, {}
        for cls in (LitModel, CleanTargetLitModel):
            seed(8)
            model = cls(str(official.work), args)
            model.train()
            logged[cls] = recorder(model)
            copy = concepts.clone()
            step_batch = (data[0], (data[1][0], copy)) if dataset == "celeba" else (data[0], data[1], copy)
            seed(9)
            model.training_step(step_batch, 0)
            mutated[cls] = not torch.equal(copy, concepts)
        original, clean = logged[LitModel], logged[CleanTargetLitModel]
        assert original["epoch_loss_cy"] == clean["epoch_loss_cy"] and original["epoch_loss_xy"] == clean["epoch_loss_xy"]
        assert not mutated[CleanTargetLitModel]
        if dataset == "cub":
            assert mutated[LitModel], "official CUB code should perturb the batch concepts in place"
            assert original["epoch_loss_c"] != clean["epoch_loss_c"]
            seed(8)
            model = CleanTargetLitModel(str(official.work), args).train()
            seed(9)
            _, _, e_concept = model.network(data[0], concepts.clone(), True, use_cy=False)  # same dropout draws
            expected = float(EBMLoss_concept(list(range(112)), "cpu")(e_concept, concepts))
            assert abs(clean["epoch_loss_c"] - expected) < 1e-5
        else:
            assert not mutated[LitModel] and original == clean, "CelebA: clean targets must equal official ECBM"


def test_factory_and_ga_litmodel(official):
    """The factory returns the official LitModel for "ecbm"; GALitModel trains and validates on both batch layouts."""
    import torch
    from LitModel import LitModel
    from ga_ecbm.litmodels import BaselineLitModel, CleanTargetLitModel, GALitModel, build_litmodel
    from ga_ecbm.variants import VARIANTS
    for variant, spec in VARIANTS.items():
        model = build_litmodel(str(official.work), make_args("cub", repro_variant=variant))
        expected = {"ecbm": LitModel, "ecbm_clean_targets": CleanTargetLitModel, "cbm": BaselineLitModel,
                    "cem": BaselineLitModel}.get(variant, GALitModel)
        assert type(model) is expected, (variant, type(model))
        if spec["kind"] == "ga":
            s = model.network.switches
            assert (s.gate, s.loss_post, s.loss_int, s.loss_mono) == (
                spec["ga_gate"], spec["ga_loss_post"], spec["ga_loss_int"], spec["ga_loss_mono"]), variant
    for dataset in ("cub", "celeba"):
        args = make_args(dataset, repro_variant="ga")
        model = build_litmodel(str(official.work), args)
        assert model.network.gate_init == {"cub": -3.1, "celeba": -1.4}[dataset]
        assert model.network.n_groups == {"cub": 28, "celeba": 6}[dataset]
        logged = recorder(model)
        loss = model.training_step(batch(args, celeba_layout=dataset == "celeba"), 0)
        assert torch.isfinite(loss)
        if dataset == "celeba":
            assert "gate_w_6" in logged
        model.validation_step(batch(args, celeba_layout=dataset == "celeba"), 0)
    with pytest.raises(KeyError):
        build_litmodel(str(official.work), make_args("cub", repro_variant="nope"))
