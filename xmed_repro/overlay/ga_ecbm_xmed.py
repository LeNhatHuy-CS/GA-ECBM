"""GA-ECBM inside the official ECBM code (xmed-lab/ECBM, commit d38c43a), for CUB and CelebA, with ablation switches.

Same model and loss as cub/ga_ecbm.py, the code that ran on Kaggle:
- kept from ECBM: ResNet-101 backbone, image->label energy E_class and image->concept energy E_concept of EBM_GL;
- replaced: E_global(c, y) = -(b_y + sum_k theta[y, k] * c_k), an additive table instead of the MLP on the concept vector,
  so p(y | x, verified concepts) and p(c_k | x, ...) are exact and closed-form (no gradient inference);
- gate: when k concept groups are verified, E_class is multiplied by w(k) = exp(-sum_{j<=k} softplus(a_j)), w(0) = 1.

Differences from cub/ga_ecbm.py (tests/test_xmed_repro.py checks that with the default switches the CUB model has the
same parameters and the same losses as cub/ga_ecbm.py):
- concept groups come from the dataset: the 28 groups of data/cub.py for CUB, one group per concept for CelebA (the
  official CelebA intervention is per concept);
- gate init per dataset: CUB -3.1 (w(28) = 0.29, as before), CelebA -1.4 (w(6) = 0.27, same rule);
- the switches of repro_variants.py turn parts off for the ablations;
- map_decode: joint MAP decision, used by score.py as an inference-only variant.

Round-7 switches (training recipe chosen on Derm7pt dx5 in 12/2026, "ga_r7"; all off by default, so every earlier
variant computes exactly what it computed before):
- concept_nll_sum:     concept NLL of the posterior summed over the concepts (the scale of the official L_xc, which
                       is also a sum over concepts) instead of the mean;
- clean_xc:            L_xc on the clean concepts (the official CUB code writes the cy_augment perturbation into the
                       batch, so the official L_xc sees perturbed concepts; on CelebA the two are the same);
- concept_nll_head:    concept NLL computed with theta, b_y and E_class detached (same value; only E_concept trains);
- concept_nll_notrunk: the E_concept of that NLL is recomputed from the detached backbone embedding with the same
                       dropout masks, so the concept NLL trains the concept head only, not the backbone (needs
                       concept_nll_head).
- concept_nll_group:   (round 7g, 06/12/2026) concept NLL averaged inside each intervention group, then summed over
                       the groups: one unit per group, as on Derm7pt (7 groups); CUB 28 units instead of 112, CelebA
                       (one concept per group) the same value as concept_nll_sum. Exclusive with concept_nll_sum.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from networks.EBM import ECBM

GATE_INIT = {"cub": -3.1, "celeba": -1.4}


@dataclass
class GASwitches:
    gate: str = "learned"          # "learned" | "frozen" | "unit"
    loss_post: bool = True
    loss_int: bool = True
    loss_mono: bool = True
    gate_init: float = None         # None: GATE_INIT of the dataset
    concept_nll_sum: bool = False   # round 7 (see the module docstring)
    clean_xc: bool = False
    concept_nll_head: bool = False
    concept_nll_notrunk: bool = False
    concept_nll_group: bool = False

    @classmethod
    def from_args(cls, args):
        return cls(gate=getattr(args, "ga_gate", "learned"), loss_post=bool(getattr(args, "ga_loss_post", True)),
                   loss_int=bool(getattr(args, "ga_loss_int", True)), loss_mono=bool(getattr(args, "ga_loss_mono", True)),
                   gate_init=getattr(args, "ga_gate_init", None),
                   concept_nll_sum=bool(getattr(args, "ga_concept_nll_sum", False)),
                   clean_xc=bool(getattr(args, "ga_clean_xc", False)),
                   concept_nll_head=bool(getattr(args, "ga_concept_nll_head", False)),
                   concept_nll_notrunk=bool(getattr(args, "ga_concept_nll_notrunk", False)),
                   concept_nll_group=bool(getattr(args, "ga_concept_nll_group", False)))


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
        assert self.switches.gate in ("learned", "frozen", "unit"), self.switches.gate
        assert self.switches.concept_nll_head or not self.switches.concept_nll_notrunk, \
            "concept_nll_notrunk needs concept_nll_head (as on Derm7pt)"
        assert not (self.switches.concept_nll_sum and self.switches.concept_nll_group), \
            "concept_nll_sum and concept_nll_group are exclusive"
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
        # 1 / size of the concept's group: summing NLL * weight over concepts = sum over groups of the group mean
        group_weight = torch.zeros(cpt_size)
        for indices in self.groups:
            group_weight[indices] = 1.0 / len(indices)
        self.register_buffer("group_weight", group_weight, persistent=False)

    def energies(self, images, notrunk_copy=False):
        """Official E_class [B, C] and E_concept [B, K, 2]; E_concept[..., s] is the energy of state s.

        notrunk_copy (round 7): also return E_concept recomputed by the head on the detached embedding, with the random
        state of the main pass (same dropout masks, so the same values); fork_rng then puts the random state back to
        where the main pass left it, so every later random draw is unchanged.
        """
        emb = self.backbone(images)
        if not notrunk_copy:
            e_class, _, e_concept = self.energy_model(emb, None, True, use_cy=False)
            return e_class, e_concept
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state(emb.device) if emb.is_cuda else None
        e_class, _, e_concept = self.energy_model(emb, None, True, use_cy=False)
        with torch.random.fork_rng(devices=[emb.device.index] if emb.is_cuda else []):
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state(cuda_state, emb.device)
            _, _, e_concept_detached_trunk = self.energy_model(emb.detach(), None, True, use_cy=False)
        return e_class, e_concept, e_concept_detached_trunk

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

    def concept_posterior_head_only(self, e_class, e_concept):
        """Round 7: p(c_k = 1 | x) as in posterior(), with theta, b_y and E_class detached: same value, gradient only
        into E_concept (also through p(y | x))."""
        t1 = -e_concept.float()[..., 1][:, None, :] + self.theta.detach()[None]
        t0 = (-e_concept.float()[..., 0])[:, None, :].expand_as(t1)
        log_p_y = (-e_class.float().detach() + self.label_bias.detach()[None]
                   + torch.logaddexp(t0, t1).sum(-1)).log_softmax(-1)
        return (log_p_y.exp()[:, :, None] * torch.sigmoid(t1 - t0)).sum(1)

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
    if switches.concept_nll_notrunk:
        e_class, e_concept, e_concept_nll = model.energies(images, notrunk_copy=True)
    else:
        e_class, e_concept = model.energies(images)
        e_concept_nll = e_concept
    perturbed = head.cy_augment(c_gt=concepts.unsqueeze(-1), permute_ratio=head.cy_concept_perturb_prob,
                                permute_prob=head.cy_sample_perturb_prob).squeeze(-1)
    loss_xy = loss_label(e_class, labels)
    loss_cy = loss_label(-model.global_score(perturbed), labels)       # EBMLoss_label takes energies
    loss_xc = loss_concept(e_concept, clean if switches.clean_xc else concepts)   # round 7: clean targets
    w_xy, w_xc, w_cy = weights
    base = w_xy * loss_xy + w_xc * loss_xc + w_cy * loss_cy

    device_type = "cuda" if images.is_cuda else "cpu"
    zero = e_class.new_zeros((), dtype=torch.float)
    with torch.autocast(device_type=device_type, enabled=False):
        count, n_groups = len(labels), model.n_groups
        log_p_y, p_c = model.posterior(e_class, e_concept)
        joint = zero
        if switches.loss_post:
            p_for_nll = model.concept_posterior_head_only(e_class, e_concept_nll) if switches.concept_nll_head else p_c
            concept_nll = F.binary_cross_entropy(p_for_nll.clamp(1e-6, 1 - 1e-6), clean.float(), reduction="none")
            if switches.concept_nll_group:
                concept_nll = (concept_nll * model.group_weight).sum(1).mean()
            else:
                concept_nll = concept_nll.sum(1).mean() if switches.concept_nll_sum else concept_nll.mean()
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
