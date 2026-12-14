# Fallible verifier: plan and criteria (written before any noisy run)

Question: the paper verifies concepts with their annotated values, a verifier who never errs. What happens to
GA-ECBM and to ECBM when the verifier answers some of the verified groups wrongly?

## Design (fixed before running)

- Models: the trained runs of the paper, three seeds (42, 123, 2026), CUB and CelebA. ECBM scored as in the
  official code (`official`); GA-ECBM with its learned image weight w(k) (`posterior`). GA-ECBM scored with w = 1
  (`gate_off`) is reported as a description only.
- Plan: the same verified subsets as in the paper (CUB: 47 subsets of the 28 groups; CelebA: all 64 subsets of the
  6 concepts).
- Wrong answers (`ga_ecbm.scoring.protocol.noisy_answers`): for every image n and group g, one uniform number u and
  one donor image are drawn once (seed 2027). The pair (n, g) is answered wrongly when u < ρ: the group then takes
  the values it has in the donor, an image whose values of g differ (CUB: another bird's annotation of the group;
  CelebA: the flipped concept). The draws depend only on the image order, the annotations and the seed, so every
  model, seed and subset sees the same answers, and the wrong answers at ρ = 0.1 stay wrong, with the same answer,
  at ρ = 0.2.
- Rates: ρ = 0.1 and 0.2. ρ = 0 is the existing scoring of the paper (`results/runs`).
- Metrics are computed against the annotations, as in the paper: intervention AUC; harm and help (share of
  images turned correct → wrong and wrong → correct, averaged over the levels > 0); class accuracy with every group
  verified.
- Order: the validation split first (`noise_val`), only to check the code on the real models; nothing is chosen
  on it. If it shows a bug, the code is fixed and validation is scored again. Then the test split, once
  (`noise_test`). Every result is reported, whatever it shows.

## Criteria (test split, per dataset and per ρ, GA-ECBM vs ECBM official, paired by seed)

1. Advantage kept: intervention AUC of GA-ECBM minus that of ECBM ≥ +0.010 on average and > 0 for 3/3 seeds.
2. Harm stays lower: harm of ECBM minus harm of GA-ECBM ≥ 1.0 percentage point on average and > 0 for 3/3 seeds.

Verdict: KEPT if 1 and 2 hold, PARTLY if one holds, NOT KEPT if neither.

Degradation (secondary): drop = intervention AUC at ρ = 0 minus at ρ, per model and seed. GA-ECBM degrades less if
drop(ECBM) − drop(GA-ECBM) ≥ 0.010 on average and > 0 for 3/3 seeds; ECBM degrades less if the reverse holds;
otherwise SIMILAR.

Descriptive only, no verdict: help, help − harm, class accuracy with every group verified, the curves per verified
ratio, GA-ECBM scored with w = 1, and the validation numbers.

These analyses were added after the main test results of the paper were known; they are reported as a robustness
analysis, not as a pre-specified endpoint of the paper.
