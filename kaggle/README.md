# Earlier Kaggle runs: CUB-200-2011, 100 epochs, FP16

These are the first experiments with GA-ECBM, run before the main experiments of the paper (`ga_ecbm/`, 300 epochs,
FP32, official configuration). They trained for 100 instead of 300 epochs (Kaggle session limit) in FP16 on one T4, so
they do not use the official training schedule; the paper does not report them. They are kept because they are a
second, independent implementation of GA-ECBM (`tests/test_model.py` checks that `ga_ecbm/model.py` gives the same
parameters and losses as `ga_ecbm.py` here).

GA-ECBM is added to the official ECBM code (`xmed-lab/ECBM`, commit `d38c43a`) with as few changes as possible:

- `ga_ecbm.py`: `GAECBM` subclasses the official `ECBM`, removes the MLP concept–label energy, and adds the additive
  score table `theta` (200 classes × 112 concepts), the label bias and the 28-step gate (initial `a_i = -3.1`, so
  `w(28) ≈ 0.29`). `posterior()` gives the exact label and concept posteriors for any set of verified concepts.
  `ga_losses()` keeps the official 3 : 1 : 1 loss and adds the marginal, intervention and monotonicity terms.
- `ga_litmodel.py`: `GALitModel` subclasses the official `LitModel` (same optimizer, scheduler and checkpointing).
- `official_repo.patch`: the edits the notebooks make to the official files (FP16, checkpointing, data paths).

To use the modules outside the notebooks: clone the official repository at commit `d38c43a`, `git apply
official_repo.patch`, copy the two modules into the clone, set `CUB_DATA_DIR`, and run `main.py` as in the official
README.

## Notebooks (`notebooks/seed<seed>/`)

For each seed (42, 123, 2026), run the three notebooks in order: `ecbm_cub*_kaggle.ipynb` trains ECBM with the
official code (about 4 h), `ga_ecbm_cub*_kaggle.ipynb` trains GA-ECBM (about 4 h), and `*score_kaggle.ipynb` scores
both on the same intervention protocol (about 3 h, most of it ECBM's iterative inference).
`notebooks/build_seed_notebooks.py` builds the seed 123 / 2026 notebooks from the seed 42 ones.

Section headings in the notebooks are in Vietnamese; the GA-ECBM training and scoring notebooks share this structure:

| § | Content |
|---|---|
| 1 | Configuration: epochs, seed, gate initialization, intervention levels, decision criteria fixed before the run, `EVALUATE_TEST` |
| 2–3 | Utilities, GPU check |
| 4–5 | Clone the official code at the fixed commit, install PyTorch Lightning 1.6.4 and torchmetrics 0.9.3 |
| 6–7 | Download CUB-200-2011 and the processed splits, check them, place them where the official code reads them |
| 8 | Minimal edits to the official code and the GA-ECBM modules (written into the clone, saved to `patches.diff`) |
| 9 | Numerical checks of the closed-form posterior against brute-force enumeration |
| 10–11 | GPU memory and speed benchmark (chooses FP16), short end-to-end smoke run |
| 12–13 | Train GA-ECBM (resumes from a checkpoint when one is attached; skipped in the scoring notebooks), learning curves |
| 14 | Shared scoring protocol: 0–100% of the 28 groups verified, five random subsets per level, help/harm, unverified-concept accuracy |
| 15–16 | Score GA-ECBM (closed form) and the official ECBM checkpoint (official Adam-based inference) with the same protocol |
| 17 | Comparison with the criteria fixed before the run; writes `results.json`, `summary.json`, `comparison.csv` |

The ECBM notebooks (`ecbm_cub*_kaggle.ipynb`) run the official training (§ 1–12) and, for seed 42, the official
test-set evaluation.

## Results (`results/`)

`results/seed<seed>/` holds the unchanged outputs of the score notebooks (`results.json`, `summary.json`,
`comparison.csv`, the patch that was applied). To aggregate the three seeds:

```bash
python kaggle/scripts/cub_three_seeds.py kaggle/results/cub_three_seeds.json \
    kaggle/results/seed42/results.json kaggle/results/seed123/results.json kaggle/results/seed2026/results.json
```

| Model | Class acc. | Concept acc. | Overall concept acc. | Intervention AUC | Harm (%) |
|---|---|---|---|---|---|
| *Validation set (3 seeds, 100 epochs)* | | | | | |
| ECBM | 0.723 ± 0.012 | 0.958 ± 0.003 | 0.559 ± 0.013 | 0.838 ± 0.014 | 2.68 ± 0.14 |
| GA-ECBM | 0.740 ± 0.006 | 0.963 ± 0.001 | 0.634 ± 0.008 | 0.876 ± 0.003 | 0.01 ± 0.01 |
| *Test set (3 seeds, 100 epochs)* | | | | | |
| ECBM | 0.738 ± 0.025 | 0.960 ± 0.005 | 0.575 ± 0.029 | 0.844 ± 0.015 | 2.83 ± 0.21 |
| GA-ECBM | 0.760 ± 0.003 | 0.965 ± 0.001 | 0.651 ± 0.006 | 0.886 ± 0.003 | 0.03 ± 0.01 |

Mean ± s.d. over seeds; ECBM uses the official iterative intervention. Harm: share of all images turned from correct
to wrong by an intervention, averaged over 10–100% of the 28 concept groups verified.
