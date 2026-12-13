"""GA-ECBM: ECBM with an additive global energy, an exact intervention posterior and a gated image term.

The model reuses the official ECBM code (xmed-lab/ECBM, commit d38c43a), which must be importable (see
ga_ecbm.official):
- kept from ECBM: the ResNet-101 backbone, the image->label energy E_class and the image->concept energy E_concept of
  EBM_GL;
- replaced: the global energy E_global(c, y) = -(b_y + sum_k theta[y, k] * c_k), an additive table instead of the
  MLP on the concept vector, so that p(y | x, verified concepts) and p(c_k | x, verified concepts) are exact and in
  closed form (no gradient search);
- added: a gate on the image term. With k concept groups verified, E_class is multiplied by
  w(k) = exp(-sum_{j<=k} softplus(a_j)), w(0) = 1.

Intervention groups come from the dataset: the 28 groups of data/cub.py for CUB, one group per concept for CelebA
(the official CelebA intervention is per concept). The gate starts with equal steps chosen by one rule on both
datasets, an image weight of about 0.3 with every group verified: CUB -3.1 (w(28) = 0.29), CelebA -1.4
(w(6) = 0.27).

With the default switches the CUB model has the same parameters and losses as kaggle/ga_ecbm.py, the code of the
earlier Kaggle runs (tests/test_model.py checks it). The switches turn parts off for the ablations
(ga_ecbm.variants).
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from networks.EBM import ECBM

GATE_INIT = {"cub": -3.1, "celeba": -1.4}


@dataclass
class GASwitches:
    """Parts of GA-ECBM that the ablations turn off (all on by default)."""

    gate: str = "learned"          # "learned": w(k) trained; "unit": w(k) = 1 for every k
    loss_post: bool = True         # marginal-likelihood term NLL(y | x) + BCE(p(c | x), c)
    loss_int: bool = True          # intervention term NLL(y | x, c_S)
    loss_mono: bool = True         # monotonicity term; needs loss_int
    gate_init: float = None        # None: GATE_INIT of the dataset

    @classmethod
    def from_args(cls, args):
        return cls(gate=getattr(args, "ga_gate", "learned"), loss_post=bool(getattr(args, "ga_loss_post", True)),
                   loss_int=bool(getattr(args, "ga_loss_int", True)), loss_mono=bool(getattr(args, "ga_loss_mono", True)),
                   gate_init=getattr(args, "ga_gate_init", None))


def concept_groups(dataset, cpt_size):
    """Intervention groups: CUB uses the official CONCEPT_GROUP_MAP (28 groups), CelebA one group per concept."""
    if dataset == "cub":
        from data.cub import CONCEPT_GROUP_MAP
        groups = [list(indices) for indices in CONCEPT_GROUP_MAP.values()]
    else:
        groups = [[k] for k in range(cpt_size)]
    assert sorted(i for g in groups for i in g) == list(range(cpt_size)), "groups must cover every concept once"
    return groups


class GAECBM(ECBM):
    def __init__(self, args, emb_size, cpt_size, hid_size, n_classes, switches=None):
        super().__init__(args, emb_size=emb_size, cpt_size=cpt_size, hid_size=hid_size, n_classes=n_classes)
        self.switches = switches or GASwitches.from_args(args)
        assert self.switches.gate in ("learned", "unit"), self.switches.gate
        self.groups = concept_groups(args.dataset, cpt_size)
        self.n_groups = len(self.groups)
        init = self.switches.gate_init
        self.gate_init = float(GATE_INIT[args.dataset] if init is None else init)
        head = self.energy_model
        del head.concept_proj, head.fc_c, head.classifier_cy        # official E_global MLP: not used
        self.theta = nn.Parameter(torch.zeros(n_classes, cpt_size))  # theta[y, k]: score of concept k = 1 for label y
        self.label_bias = nn.Parameter(torch.zeros(n_classes))       # b_y
        self.gate_steps = nn.Parameter(torch.full((self.n_groups,), self.gate_init),
                                       requires_grad=self.switches.gate == "learned")
        group_of = torch.zeros(cpt_size, dtype=torch.long)
        for g, indices in enumerate(self.groups):
            group_of[indices] = g
        self.register_buffer("group_of", group_of, persistent=False)

    def energies(self, images):
        """Official E_class [B, C] and E_concept [B, K, 2]; E_concept[..., s] is the energy of state s."""
        e_class, _, e_concept = self.energy_model(self.backbone(images), None, True, use_cy=False)
        return e_class, e_concept

    def gate(self, verified_groups):
        """w(k) for a tensor of group counts k."""
        if self.switches.gate == "unit":
            return torch.ones(verified_groups.shape, device=self.gate_steps.device)
        w = torch.exp(-torch.cat([self.gate_steps.new_zeros(1), torch.cumsum(F.softplus(self.gate_steps), 0)]))
        return w[verified_groups]

    def global_score(self, concepts):
        """-E_global(c, y) for every y: [B, C]."""
        return self.label_bias + concepts.float() @ self.theta.t()

    def _terms(self, e_concept):
        t1 = -e_concept.float()[..., 1][:, None, :] + self.theta[None]      # [B, C, K]: log-score of c_k = 1 given y
        t0 = (-e_concept.float()[..., 0])[:, None, :].expand_as(t1)         # c_k = 0
        return t0, t1

    def posterior(self, e_class, e_concept, mask=None, values=None, class_weight=None):
        """log p(y | x, c_S) [B, C] and p(c_k = 1 | x, c_S) [B, K]; computed in FP32.

        mask [B, K] marks the verified concepts, values [B, K] their true values, class_weight [B] the image weight.
        """
        e_class = e_class.float()
        t0, t1 = self._terms(e_concept)
        per_concept = torch.logaddexp(t0, t1)
        p1_given_y = torch.sigmoid(t1 - t0)
        if mask is not None:
            observed = torch.where(values[:, None, :].bool(), t1, t0)
            per_concept = torch.where(mask[:, None, :], observed, per_concept)
            p1_given_y = torch.where(mask[:, None, :], values[:, None, :].float(), p1_given_y)
        weight = 1.0 if class_weight is None else class_weight.float()[:, None]
        log_p_y = (-weight * e_class + self.label_bias[None] + per_concept.sum(-1)).log_softmax(-1)
        return log_p_y, (log_p_y.exp()[:, :, None] * p1_given_y).sum(1)

    def map_decode(self, e_class, e_concept, mask=None, values=None, class_weight=None):
        """Joint MAP: argmax over (y, c) of p(y, c | x, c_S). Returns labels [B] and concepts [B, K] (int64)."""
        e_class = e_class.float()
        t0, t1 = self._terms(e_concept)
        best = torch.maximum(t0, t1)
        choose_one = t1 > t0
        if mask is not None:
            observed = torch.where(values[:, None, :].bool(), t1, t0)
            best = torch.where(mask[:, None, :], observed, best)
            choose_one = torch.where(mask[:, None, :], values[:, None, :].bool(), choose_one)
        weight = 1.0 if class_weight is None else class_weight.float()[:, None]
        labels = (-weight * e_class + self.label_bias[None] + best.sum(-1)).argmax(-1)
        return labels, choose_one[torch.arange(len(labels), device=labels.device), labels].long()


def ga_losses(model, loss_label, loss_concept, images, labels, concepts, weights=(3, 1, 1)):
    """GA-ECBM loss for one batch.

    Returns (training loss, validation loss as in the official code, components, (e_class, e_concept, clean concepts,
    log p(y | x), p(c | x))).
    The official 3 : 1 : 1 part calls the official loss functions and cy_augment, as in the official forward pass: on CUB
    cy_augment writes the perturbation in place into `concepts`, so the official L_xc sees perturbed concepts, as in the
    official code. The added terms use clean concepts (a copy taken before the perturbation).
    """
    switches = model.switches
    clean = concepts.clone()
    head = model.energy_model
    e_class, e_concept = model.energies(images)
    perturbed = head.cy_augment(c_gt=concepts.unsqueeze(-1), permute_ratio=head.cy_concept_perturb_prob,
                                permute_prob=head.cy_sample_perturb_prob).squeeze(-1)
    loss_xy = loss_label(e_class, labels)
    loss_cy = loss_label(-model.global_score(perturbed), labels)       # EBMLoss_label takes energies
    loss_xc = loss_concept(e_concept, concepts)
    w_xy, w_xc, w_cy = weights
    base = w_xy * loss_xy + w_xc * loss_xc + w_cy * loss_cy

    device_type = "cuda" if images.is_cuda else "cpu"
    zero = e_class.new_zeros((), dtype=torch.float)
    with torch.autocast(device_type=device_type, enabled=False):
        count, n_groups = len(labels), model.n_groups
        log_p_y, p_c = model.posterior(e_class, e_concept)
        joint = zero
        if switches.loss_post:
            concept_nll = F.binary_cross_entropy(p_c.clamp(1e-6, 1 - 1e-6), clean.float(), reduction="none").mean()
            joint = F.nll_loss(log_p_y, labels) + concept_nll
        loss_int, mono = zero, zero
        if switches.loss_int:
            groups = torch.rand(count, n_groups, device=images.device) < torch.rand(count, 1, device=images.device)
            drop = torch.rand(count, device=images.device) < 0.5              # half of the cases switch the image off
            k = groups.sum(1)
            w_k = torch.where(drop, torch.zeros_like(k, dtype=torch.float), model.gate(k))
            log_int, _ = model.posterior(e_class, e_concept, groups[:, model.group_of], clean, w_k)
            loss_int_each = F.nll_loss(log_int, labels, reduction="none")
            loss_int = loss_int_each.mean()
            if switches.loss_mono:
                extra = torch.multinomial((~groups).float() + 1e-9, 1).squeeze(1)  # verify one more group
                groups_more = groups.clone()
                groups_more[torch.arange(count, device=images.device), extra] = True
                k_more = groups_more.sum(1)
                w_more = torch.where(drop, torch.zeros_like(k_more, dtype=torch.float), model.gate(k_more))
                log_more, _ = model.posterior(e_class, e_concept, groups_more[:, model.group_of], clean, w_more)
                mono = F.relu(F.nll_loss(log_more, labels, reduction="none") - loss_int_each).mean()
    total = base + joint + loss_int + mono
    val_like = loss_xc + loss_xy + loss_cy                                   # as in the official validation_step
    parts = {"xy": loss_xy, "xc": loss_xc, "cy": loss_cy, "joint": joint, "int": loss_int, "mono": mono}
    return total, val_like, parts, (e_class, e_concept, clean, log_p_y, p_c)
