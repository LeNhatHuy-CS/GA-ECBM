# CBM / CEM baselines and ECBM (keep-image) with wrong answers, CelebA: plan and criteria

Written on 15 December 2026, before any of these runs: no CBM or CEM had been trained, and ECBM (keep-image) had not
been scored with wrong answers, on any split.

## Questions

A. The analysis with wrong answers (`results/noise/PLAN.md`) compared GA-ECBM with ECBM scored as in the official
   code. On CelebA, ECBM scored with the image kept in its second round (keep-image) reached GA-ECBM's intervention AUC
   without wrong answers (test: 0.403 vs 0.399) with about 40 times its harm (7.48 % vs 0.19 %). When 10 % or 20 % of
   the verified concepts are answered wrongly, does GA-ECBM keep the lower harm, and how does the AUC gap change?
B. The paper compares interventions only within the ECBM family. How do GA-ECBM's interventions compare with a
   concept bottleneck model (CBM) and a concept embedding model (CEM) trained under the same conditions?

Scope: CelebA only, because of the fixed compute budget left for the paper. On CUB the same work would cost several
times more (ECBM's gradient inference with wrong answers took about 4.8 GPU-hours per seed and rate). For A this matters
little: on CUB the keep-image and official scorings of ECBM were close without wrong answers (test intervention AUC
0.893 vs 0.891, harm 1.23 % vs 1.74 %). For B it does: CelebA's label includes two attributes that are not among the
six concepts, which favours models that keep information beyond the concepts, and CUB, the standard benchmark of
these models, is not run. A result of B is therefore stated for CelebA only.

## Design (fixed before running)

Models, three seeds (42, 123, 2026), CelebA as in the official ECBM code (6 concepts, 256 classes, split 11,818 /
1,689 / 3,376, 64 × 64 images, batch 512):

- GA-ECBM (scoring `posterior`) and ECBM (`official`, `keep_image`): the trained runs of the paper, not retrained.
  ECBM keep-image is scored again only with wrong answers (ρ = 0.1, 0.2); at ρ = 0 its existing scoring is used.
- CBM (`cbm`, jobs `cel_cbm_s<seed>`): joint CBM. Concept probabilities = sigmoid of a linear layer on the backbone
  features; label logits = a linear layer on the concept probabilities. Loss: cross-entropy of the label
  + 10 × binary cross-entropy of the concepts. No training interventions.
- CEM (`cem`, jobs `cel_cem_s<seed>`): per concept, a context generator (linear layer + LeakyReLU) gives a positive
  and a negative embedding of size 32; one probability generator shared by the concepts gives p_k; the bottleneck is
  p_k · positive + (1 − p_k) · negative; label logits = a linear layer on the six mixed embeddings. Loss: as CBM, with
  the concept term on p before any training intervention. Training interventions: in every training batch each
  concept is replaced by its annotation with probability 0.25 (one draw per concept, shared by the batch).

Training of CBM and CEM follows ECBM's setup, so that the five models differ only in the head, the loss and the
inference: the official backbone (`networks/backbone.get_model`: ResNet-101, ImageNet V2 weights, 2048 features,
trained end to end), the official CelebA data code, SGD with learning rate 0.01, momentum 0.9 and weight decay 4e-5,
ReduceLROnPlateau on the training loss, 300 epochs, FP32, the last-epoch checkpoint. The head and loss settings come
from the CelebA configuration of the official CEM code (mateoespinosa/cem, commit d67716cf84,
`experiments/configs/celeba.yaml`): concept loss weight 10, sigmoid concept probabilities, CEM embedding size 32,
LeakyReLU, a shared probability generator, training interventions at 0.25 for CEM only (in that code
`training_intervention_prob` is passed to CEM-type models only). That configuration's other settings are replaced by
ECBM's: ResNet-34 → ResNet-101, learning rate 0.005 → 0.01, weight decay 4e-6 → 4e-5, 150 → 300 epochs (batch 512
is the same). The CBM and CEM heads read the 2048 pooled features of the backbone, as ECBM's heads do (in the
CEM code, CBM's concept layer replaces the ResNet's last layer, and CEM's context generators read the 1000 outputs
of the ImageNet classification layer, which that code keeps). The ECBM paper also reports CBM and CEM with ResNet-101. No hyperparameter is tuned, neither on the
validation nor on the test split. Code: `ga_ecbm/baselines.py`, `ga_ecbm/litmodels.py` (`BaselineLitModel`),
`ga_ecbm/scoring/cbm_inference.py`.

Intervention of CBM and CEM (scoring `replace`): the verified concepts take the given answers (0 or 1) as their
probabilities and the label is recomputed in one pass; the unverified concepts keep their predictions. This is the
intervention of the official CEM code for sigmoid bottlenecks.

Plan of verified subsets: all 64 subsets of the six concepts, as in the paper. Wrong answers:
`ga_ecbm.scoring.protocol.noisy_answers`, seed 2027, ρ = 0.1 and 0.2, the same draws as in `results/noise/PLAN.md`:
every model sees the same wrong answers.

Metrics, against the annotations as in the paper: intervention AUC; harm and help (share of images turned correct →
wrong and wrong → correct, averaged over the levels > 0); help − harm; class accuracy with every concept verified;
without intervention: class accuracy, concept accuracy, concept Macro F1 and overall concept accuracy.

Order:

1. Stage `4s`: one epoch of a few batches per model, on the rented machine, to check the training code.
2. Stage `4`: the six training runs, each scored on the validation split.
3. Stage `extra_val`: validation split, CBM and CEM at ρ = 0, 0.1 and 0.2, ECBM keep-image at ρ = 0.1 and 0.2. The
   validation split only checks the code: the training loss decreases, the accuracies are above chance, the verified
   concepts equal the answers. Nothing is chosen on it. If it shows a bug, the code is fixed, the affected runs are
   trained or scored again, the validation split is scored again, and this is reported.
4. Stage `extra_test`: the test split, once, and only after a separate explicit approval of test scoring. Every
   result is reported, whatever it shows.

Tables: `python -m ga_ecbm.analysis.baseline_tables --split test` (also `--split val`) writes
`results/baselines/baselines_<split>.{md,json}` with the verdicts below.

## Criteria (test split, paired by seed)

B. GA-ECBM vs CBM and GA-ECBM vs CEM, at ρ = 0 (primary) and at ρ = 0.1 and 0.2 (secondary):

1. Intervention AUC of GA-ECBM minus that of the baseline ≥ +0.020 on average and > 0 for 3/3 seeds (0.020 is the
   threshold of the paper's main comparison).
2. Harm of the baseline minus harm of GA-ECBM ≥ 1.0 percentage point on average and > 0 for 3/3 seeds.

Verdict: BETTER if 1 and 2 hold, PARTLY if one holds, NOT BETTER if neither. If the reverse of a criterion holds
(the baseline ahead by the same margin and in 3/3 seeds), this is stated as well.

A. GA-ECBM vs ECBM (keep-image) at ρ = 0.1 and 0.2, with the criteria of `results/noise/PLAN.md`:

1. Intervention AUC of GA-ECBM minus that of ECBM (keep-image) ≥ +0.010 on average and > 0 for 3/3 seeds.
2. Harm of ECBM (keep-image) minus harm of GA-ECBM ≥ 1.0 percentage point on average and > 0 for 3/3 seeds.

Verdict: KEPT if 1 and 2 hold, PARTLY if one holds, NOT KEPT if neither. Secondary: the drop of intervention AUC from
ρ = 0 (GA-ECBM degrades less / ECBM keep-image degrades less / SIMILAR, with the margin 0.010 and 3/3 seeds).

Comparison with the published values (decides the wording only): our CBM and CEM without intervention against
Table 1 of the ECBM paper (CelebA, ResNet-101, five seeds; CBM: concept 0.837, overall concept 0.381, class 0.246;
CEM: 0.867, 0.457, 0.330). "Comparable" if our mean is at most 3 points below the published value, or above it. If a
baseline is not comparable on class accuracy, any advantage of GA-ECBM over it is reported with that caveat; the
baseline is not retuned.

Descriptive only, no verdict: help, help − harm, class accuracy with every concept verified, the curves per verified
ratio, the accuracies without intervention, and the validation numbers.

## Status

This comparison was added after the paper's main test results and the analysis with wrong answers were known. It is
reported as an additional comparison, not as a pre-specified endpoint of the paper.
