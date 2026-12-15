"""Model variants trained in the paper (pure Python, no torch: also imported by the job list).

A job config sets "repro_variant" to one key of VARIANTS; ga_ecbm.litmodels.build_litmodel expands it into switches
and builds the matching LightningModule. "ecbm" is the official LitModel, unchanged.

GA-ECBM switches (all at their default = full GA-ECBM):
- ga_gate:      "learned" (w(k) trained) or "unit" (w(k) = 1 for every k);
- ga_loss_post: marginal-likelihood term NLL(y | x) + BCE(p(c | x), c);
- ga_loss_int:  intervention term NLL(y | x, c_S) with random verified groups S and the image switched off for half
                of the cases;
- ga_loss_mono: monotonicity term (verifying one more group must not raise the intervention loss); needs ga_loss_int.

Baselines (kind "cbm", ga_ecbm.baselines, results/baselines/PLAN.md): "cbm" (joint CBM) and "cem" (CEM with
training interventions), with the CelebA settings of the official CEM configuration and ECBM's training setup.
"""

GA_DEFAULTS = {"ga_gate": "learned", "ga_loss_post": True, "ga_loss_int": True, "ga_loss_mono": True}

VARIANTS = {
    # official ECBM (xmed-lab LitModel, not modified)
    "ecbm": {"kind": "ecbm", "clean_targets": False},
    # ECBM clean targets: cy_augment perturbs a copy of the concepts, so L_xc is computed on the concepts as loaded.
    # The official code writes the perturbation in place into the batch tensor when it is already int64 (CUB); CelebA
    # concepts are float and .long() copies them, so on CelebA this variant is the official ECBM.
    "ecbm_clean_targets": {"kind": "ecbm", "clean_targets": True},
    # GA-ECBM, all parts
    "ga": {"kind": "ga", **GA_DEFAULTS},
    # "additive only": additive E_global + exact posterior, trained with the official 3:1:1 loss only, no gate
    "ga_base_only": {"kind": "ga", **GA_DEFAULTS, "ga_gate": "unit", "ga_loss_post": False, "ga_loss_int": False,
                     "ga_loss_mono": False},
    # "GA-ECBM, w = 1": every loss kept, image weight w(k) = 1 (the image is still switched off for half of the
    # intervention cases during training, as in GA-ECBM)
    "ga_unit_gate": {"kind": "ga", **GA_DEFAULTS, "ga_gate": "unit"},
    # baselines: joint CBM with a sigmoid bottleneck; CEM (embedding size 32) with training interventions (RandInt
    # 0.25); concept loss weight 10 for both, as in the CelebA configuration of the official CEM code
    "cbm": {"kind": "cbm", "arch": "cbm", "concept_loss_weight": 10.0, "train_intervention_prob": 0.0},
    "cem": {"kind": "cbm", "arch": "cem", "cem_emb": 32, "concept_loss_weight": 10.0, "train_intervention_prob": 0.25},
}


def expand(variant):
    """Switches of a variant; raises KeyError with the list of known variants."""
    if variant not in VARIANTS:
        raise KeyError(f"unknown repro_variant {variant!r}; known: {sorted(VARIANTS)}")
    spec = dict(VARIANTS[variant])
    if spec["kind"] == "cbm" and spec["arch"] not in ("cbm", "cem"):
        raise ValueError(f"unknown baseline architecture {spec['arch']!r}")
    if spec["kind"] == "ga" and spec["ga_loss_mono"] and not spec["ga_loss_int"]:
        raise ValueError("ga_loss_mono needs ga_loss_int")
    return spec
