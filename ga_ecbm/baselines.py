"""CBM and CEM baselines on the ECBM training setup, for the intervention comparison of results/baselines/PLAN.md.

Both models reuse the official ECBM backbone (networks.EBM.get_model: ResNet-101, ImageNet V2 weights, the final fully
connected layer removed, 2048 features) and are trained with ECBM's data, optimizer, schedule, epochs and checkpoint
(ga_ecbm.litmodels.BaselineLitModel). The heads follow the official CEM code (github.com/mateoespinosa/cem, commit
d67716cf84, cem/models/cbm.py and cem/models/cem.py) with the settings of its CelebA configuration
(experiments/configs/celeba.yaml), which is also where ECBM's CelebA task comes from:

- CBM ("Joint CBM"): concept logits = Linear(2048 -> K) of the backbone features, sigmoid probabilities form the
  bottleneck, label logits = Linear(K -> C) of the probabilities. Loss: cross-entropy of the label
  + 10 x binary cross-entropy of the concepts (concept_loss_weight 10, sigmoidal_prob true). No training interventions
  (the CEM code applies training_intervention_prob only to CEM-type models).
- CEM: for every concept a context generator Linear(2048 -> 2m) + LeakyReLU gives a positive and a negative embedding
  (m = 32), one probability generator Linear(2m -> 1) shared by all concepts gives p_k = sigmoid(.), the bottleneck
  is p_k * positive + (1 - p_k) * negative, label logits = Linear(K * m -> C). Loss: cross-entropy + 10 x binary
  cross-entropy of p (before any training intervention). Training interventions (RandInt): in every training batch
  each concept is replaced by its annotation with probability 0.25, one draw per concept shared by the batch, as in
  the CEM code.

Both heads read the 2048 pooled backbone features, as ECBM's heads do; in the CEM code CBM's concept layer replaces the
ResNet's last layer (the same structure), whereas CEM's context generators read the 1000 outputs of the ImageNet
classification layer, which that code keeps (cem/train/utils.py wrap_pretrained_model with output_dim=None).

Intervention (scoring): the probabilities of the verified concepts are set to the given answers (0 or 1), the label is
recomputed in one pass; the unverified concepts keep their predictions. This is the intervention of the CEM code for
sigmoid bottlenecks (cbm.py _concept_intervention with sigmoidal_prob, cem.py _after_interventions).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import networks.EBM as official_ebm

ARCHS = ("cbm", "cem")


class ConceptBaseline(nn.Module):
    """CBM (arch "cbm") or CEM (arch "cem") on the official ECBM backbone."""

    def __init__(self, arch, n_concepts, n_classes, emb_size=2048, cem_emb=32, concept_loss_weight=10.0,
                 train_intervention_prob=0.0):
        super().__init__()
        assert arch in ARCHS, arch
        self.arch, self.n_concepts, self.n_classes, self.cem_emb = arch, n_concepts, n_classes, cem_emb
        self.concept_loss_weight = float(concept_loss_weight)
        self.train_intervention_prob = float(train_intervention_prob)
        self.backbone = official_ebm.get_model()          # looked up at call time: the CPU tests swap in a tiny one
        if arch == "cbm":
            self.x2c = nn.Linear(emb_size, n_concepts)
            self.c2y = nn.Linear(n_concepts, n_classes)
        else:
            self.context = nn.ModuleList([nn.Sequential(nn.Linear(emb_size, 2 * cem_emb), nn.LeakyReLU())
                                          for _ in range(n_concepts)])
            self.prob = nn.Linear(2 * cem_emb, 1)            # shared by every concept (shared_prob_gen)
            self.c2y = nn.Linear(n_concepts * cem_emb, n_classes)

    @classmethod
    def from_spec(cls, args, spec):
        """Model of a variant spec (ga_ecbm.variants) with the dataset sizes of the official config `args`."""
        return cls(spec["arch"], int(args.cpt_size), int(args.n_classes), emb_size=int(args.emb_size),
                   cem_emb=spec.get("cem_emb", 32), concept_loss_weight=spec["concept_loss_weight"],
                   train_intervention_prob=spec["train_intervention_prob"])

    def heads(self, images):
        """Concept probabilities p [B, K] and, for CEM, the contexts [B, K, 2m]: everything the label head needs, so
        that scoring runs the backbone once per image and every intervention only the label head."""
        features = self.backbone(images)
        if self.arch == "cbm":
            return (torch.sigmoid(self.x2c(features)),)
        contexts = torch.stack([generator(features) for generator in self.context], 1)
        return torch.sigmoid(self.prob(contexts)).squeeze(-1), contexts

    def label_logits(self, probs, contexts=None):
        """Label logits [B, C] from (possibly intervened) concept probabilities."""
        if self.arch == "cbm":
            return self.c2y(probs)
        m = self.cem_emb
        mixed = contexts[..., :m] * probs[..., None] + contexts[..., m:] * (1 - probs[..., None])
        return self.c2y(mixed.flatten(1))

    @staticmethod
    def intervene(probs, mask=None, values=None):
        """Verified concepts (mask [B, K]) take the given values (0 / 1); the others keep their probabilities."""
        if mask is None:
            return probs
        return torch.where(mask, values.to(probs.dtype), probs)

    def predict(self, heads, mask=None, values=None):
        """(p(y) [B, C], p(c = 1) [B, K]) after an intervention, from the outputs of heads()."""
        probs = self.intervene(heads[0], mask, values)
        return self.label_logits(probs, *heads[1:]).softmax(-1), probs

    def losses(self, images, labels, concepts, train):
        """(loss, components, label logits, concept probabilities) of one batch. `train` enables RandInt (CEM)."""
        heads = self.heads(images)
        probs = heads[0]
        used = probs
        if train and self.train_intervention_prob > 0:
            draw = torch.bernoulli(torch.full((self.n_concepts,), self.train_intervention_prob, device=probs.device))
            mask = draw.bool()[None].expand_as(probs)            # one draw per concept, shared by the batch
            used = self.intervene(probs, mask, concepts)
        logits = self.label_logits(used, *heads[1:])
        task = F.cross_entropy(logits, labels)
        concept = F.binary_cross_entropy(probs.clamp(1e-7, 1 - 1e-7), concepts.float())
        loss = task + self.concept_loss_weight * concept
        return loss, {"task": task, "concept": concept}, logits, probs
