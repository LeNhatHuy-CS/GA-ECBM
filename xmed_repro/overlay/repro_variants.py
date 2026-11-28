"""Model variants of the reproduction runs (pure Python, no torch: also imported by jobs.py and run_job.py).

A job config sets "repro_variant" to one key below; repro_litmodels.build_litmodel expands it into the switches and
builds the matching LightningModule. "ecbm" is the official LitModel, unchanged.

GA-ECBM switches (all at their default = full GA-ECBM):
- ga_gate:      "learned" (w(k) trained), "frozen" (w(k) fixed at its init), "unit" (w(k) = 1 for every k);
- ga_loss_post: marginal-likelihood term  NLL(y | x) + BCE(p(c | x), c);
- ga_loss_int:  intervention term NLL(y | x, c_S) with random verified groups S and the image switched off for half
                of the cases;
- ga_loss_mono: monotonicity term (verifying one more group must not raise the intervention loss); needs ga_loss_int.
"""

GA_DEFAULTS = {"ga_gate": "learned", "ga_loss_post": True, "ga_loss_int": True, "ga_loss_mono": True}

VARIANTS = {
    # official ECBM (xmed-lab LitModel, not modified)
    "ecbm": {"kind": "ecbm", "clean_targets": False},
    # ECBM_clean_targets: cy_augment perturbs a copy of the concepts, so L_xc is computed on the concepts as loaded.
    # In the official code the perturbation is written in place into the batch tensor when it is already int64 (CUB);
    # CelebA concepts are float, .long() copies them, so on CelebA this variant is the official ECBM.
    "ecbm_clean_targets": {"kind": "ecbm", "clean_targets": True},
    # GA-ECBM, all parts
    "ga": {"kind": "ga", **GA_DEFAULTS},
    # Additive_base_only: additive E_global + exact posterior, trained with the official 3:1:1 loss only, no gate
    "ga_base_only": {"kind": "ga", **GA_DEFAULTS, "ga_gate": "unit", "ga_loss_post": False, "ga_loss_int": False,
                     "ga_loss_mono": False},
    # GA_unit_gate: every loss kept, image weight w(k) = 1 (the image is still switched off for half of the
    # intervention cases during training, as in GA-ECBM)
    "ga_unit_gate": {"kind": "ga", **GA_DEFAULTS, "ga_gate": "unit"},
    # GA_fixed_init (optional, CelebA): gate kept at its initial values
    "ga_fixed_init": {"kind": "ga", **GA_DEFAULTS, "ga_gate": "frozen"},
    # GA_no_mono (optional, CelebA): no monotonicity term
    "ga_no_mono": {"kind": "ga", **GA_DEFAULTS, "ga_loss_mono": False},
}


def expand(variant):
    """Switches of a variant; raises KeyError with the list of known variants."""
    if variant not in VARIANTS:
        raise KeyError(f"unknown repro_variant {variant!r}; known: {sorted(VARIANTS)}")
    spec = dict(VARIANTS[variant])
    if spec["kind"] == "ga" and spec["ga_loss_mono"] and not spec["ga_loss_int"]:
        raise ValueError("ga_loss_mono needs ga_loss_int")
    return spec
