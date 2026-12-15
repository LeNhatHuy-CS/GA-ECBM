"""LightningModules of the runs and the factory that the patched main.py imports as `LitModel`.

main.py builds the model with `LitModel(exp_dir, args)`; after ga_ecbm.official.patch that name is `build_litmodel`,
which reads `args.repro_variant` (ga_ecbm.variants) and returns:
- "ecbm": the official LitModel itself (class not modified);
- "ecbm_clean_targets": CleanTargetLitModel, the official LitModel with cy_augment applied to a copy of the concepts;
- every GA-ECBM variant: GALitModel with the switches of the variant;
- the baselines "cbm" and "cem": BaselineLitModel (ga_ecbm.baselines).
Optimizer, scheduler (ReduceLROnPlateau on epoch_loss_epoch), checkpoint key (epoch_val_loss) and logging are the
official ones for every variant.
"""
import logging

import torch

from LitModel import LitModel as OfficialLitModel
from ga_ecbm.baselines import ConceptBaseline
from ga_ecbm.model import GAECBM, GASwitches, ga_losses
from ga_ecbm.variants import expand


def build_litmodel(logdir, args):
    variant = getattr(args, "repro_variant", "ecbm")
    spec = expand(variant)
    for key, value in spec.items():          # make the effective switches visible in args (logged by LitModel)
        if key.startswith("ga_") or key == "clean_targets":
            setattr(args, key, value)
    if spec["kind"] == "ecbm":
        model = CleanTargetLitModel(logdir, args) if spec["clean_targets"] else OfficialLitModel(logdir, args)
    elif spec["kind"] == "cbm":
        model = BaselineLitModel(logdir, args, spec)
    else:
        model = GALitModel(logdir, args)
    logging.info("repro_variant=%s class=%s spec=%s", variant, type(model).__name__, spec)
    return model


def split_batch(batch, dataset):
    """Official batch layouts: CUB (images, labels, concepts), CelebA (images, (labels, concepts))."""
    if dataset == "celeba":
        images, (labels, concepts) = batch
    else:
        images, labels, concepts = batch
    return images, labels, concepts


class CleanTargetLitModel(OfficialLitModel):
    """ECBM clean targets: official LitModel; cy_augment perturbs a copy of the concepts instead of the batch tensor.

    E_global is still trained on perturbed concepts (the returned copy), while L_xc and the logged concept accuracies
    use the concepts as loaded. No random number is drawn differently, so for the same seed only L_xc changes.
    """

    def __init__(self, logdir, args):
        super().__init__(logdir, args)
        head = self.network.energy_model
        official_augment = head.cy_augment

        def augment_copy(c_gt, permute_ratio, permute_prob=0.2):
            return official_augment(c_gt.clone(), permute_ratio, permute_prob)

        head.cy_augment = augment_copy           # instance attribute: the state_dict is unchanged


def _accuracy(pred, target):
    return (pred == target).float().mean()


class GALitModel(OfficialLitModel):
    """GA-ECBM; same structure as kaggle/ga_litmodel.py, with the CelebA batch layout and the ablation switches."""

    def __init__(self, logdir, args):
        super().__init__(logdir, args)
        self.network = GAECBM(args=args, emb_size=args.emb_size, cpt_size=args.cpt_size, hid_size=args.hid_size,
                              n_classes=args.n_classes, switches=GASwitches.from_args(args))
        n = self.network.n_groups
        self.gate_log_points = sorted({n // 4, n // 2, n})
        logging.info("GA-ECBM: dataset=%s groups=%d gate_init=%s switches=%s", args.dataset, n,
                     self.network.gate_init, self.network.switches)

    def _step(self, batch, stage):
        images, labels, concepts = split_batch(batch, self.dataset)
        total, val_like, parts, (e_class, e_concept, clean, log_p_y, p_c) = ga_losses(
            self.network, self.loss_label, self.loss_concept, images, labels, concepts,
            (self.lambda_xy, self.lambda_xc, self.lambda_cy))
        pred_c_direct = torch.argmin(e_concept, 2)
        pred_c_post = (p_c > 0.5).long()
        values = {
            # as in the official code: energies read directly, concepts compared with the batch tensor
            f"accuracy_{stage}_y_xy": _accuracy(torch.argmin(e_class, 1), labels),
            f"accuracy_{stage}_c": _accuracy(pred_c_direct, concepts),
            f"accuracy_{stage}_c_overall": (pred_c_direct == concepts).all(1).float().mean(),
            # GA-ECBM: exact posterior, compared with the clean concepts
            f"accuracy_{stage}_y_post": _accuracy(log_p_y.argmax(1), labels),
            f"accuracy_{stage}_c_post": _accuracy(pred_c_post, clean),
            f"accuracy_{stage}_c_overall_post": (pred_c_post == clean).all(1).float().mean(),
        }
        for name, value in values.items():
            self.log(name, value, on_epoch=True, on_step=False)
        return total, val_like, parts, values

    def training_step(self, batch, batch_idx):
        total, _, parts, _ = self._step(batch, "train")
        self.log("epoch_loss", total, on_epoch=True)                 # the official scheduler monitors epoch_loss_epoch
        for name, value in parts.items():
            self.log(f"epoch_loss_{name}", value, on_epoch=True)
        if batch_idx == 0:
            points = torch.tensor(self.gate_log_points, device=self.device)
            for k, w in zip(self.gate_log_points, self.network.gate(points)):
                self.log(f"gate_w_{k}", w, on_epoch=True, on_step=False)
        return total

    def validation_step(self, batch, batch_idx):
        _, val_like, parts, _ = self._step(batch, "val")
        self.log("epoch_val_loss", val_like, on_epoch=True)         # ModelCheckpoint monitors this key, as official
        for name, value in parts.items():
            self.log(f"epoch_val_loss_{name}", value, on_epoch=True)
        return val_like

    def test_step(self, batch, batch_idx):
        _, _, _, values = self._step(batch, "test")
        return [values["accuracy_test_c_overall_post"].item(), values["accuracy_test_c_post"].item(),
                values["accuracy_test_y_xy"].item(), values["accuracy_test_y_post"].item()]

    def test_epoch_end(self, outputs):
        mean = torch.tensor(outputs).mean(0)
        for name, value in zip(("accuracy_test_c_overall_post", "accuracy_test_c_post", "accuracy_test_y_xy",
                                "accuracy_test_y_post"), mean):
            logging.info("%s: %s", name, float(value))


class BaselineLitModel(OfficialLitModel):
    """CBM or CEM (ga_ecbm.baselines) with the official optimizer, scheduler, logging and checkpoint key.

    The official __init__ builds an ECBM network, which is replaced here (as GALitModel does). Logged keys: epoch_loss
    (the official scheduler monitors epoch_loss_epoch), epoch_val_loss (the checkpoint key; the same weighted loss
    without training interventions), their task / concept parts, and label, concept and overall concept accuracy.
    """

    def __init__(self, logdir, args, spec):
        super().__init__(logdir, args)
        self.network = ConceptBaseline.from_spec(args, spec)
        logging.info("baseline: dataset=%s arch=%s concept_loss_weight=%s train_intervention_prob=%s", args.dataset,
                     self.network.arch, self.network.concept_loss_weight, self.network.train_intervention_prob)

    def _step(self, batch, stage):
        images, labels, concepts = split_batch(batch, self.dataset)
        loss, parts, logits, probs = self.network.losses(images, labels, concepts, train=stage == "train")
        pred_c = (probs > 0.5).long()
        values = {f"accuracy_{stage}_y": _accuracy(logits.argmax(1), labels),
                  f"accuracy_{stage}_c": _accuracy(pred_c, concepts.long()),
                  f"accuracy_{stage}_c_overall": (pred_c == concepts.long()).all(1).float().mean()}
        for name, value in values.items():
            self.log(name, value, on_epoch=True, on_step=False)
        return loss, parts, values

    def training_step(self, batch, batch_idx):
        loss, parts, _ = self._step(batch, "train")
        self.log("epoch_loss", loss, on_epoch=True)
        for name, value in parts.items():
            self.log(f"epoch_loss_{name}", value, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, parts, _ = self._step(batch, "val")
        self.log("epoch_val_loss", loss, on_epoch=True)
        for name, value in parts.items():
            self.log(f"epoch_val_loss_{name}", value, on_epoch=True)
        return loss

    def test_step(self, batch, batch_idx):
        _, _, values = self._step(batch, "test")
        return [values["accuracy_test_c_overall"].item(), values["accuracy_test_c"].item(),
                values["accuracy_test_y"].item()]

    def test_epoch_end(self, outputs):
        mean = torch.tensor(outputs).mean(0)
        for name, value in zip(("accuracy_test_c_overall", "accuracy_test_c", "accuracy_test_y"), mean):
            logging.info("%s: %s", name, float(value))
