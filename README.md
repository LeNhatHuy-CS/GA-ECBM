# GA-ECBM: Gated Additive Energy-Based Concept Bottleneck Models for Reliable Concept Interventions

Code, results and paper source for:

**GA-ECBM: Gated Additive Energy-Based Concept Bottleneck Models for Reliable Concept Interventions**<br>
Thanh Phong Nguyen, Nhat Huy Le, Van Huy Pham<br>
Ton Duc Thang University; University of Management and Technology Ho Chi Minh City

*Under submission.* The paper source is in [`paper/`](paper) ([`paper/main.pdf`](paper/main.pdf)).

<p align="center">
<img src="figures/ga_ecbm_overview.png" alt="GA-ECBM inference and intervention" width="95%"/>
</p>

Concept bottleneck models let users correct predicted concepts, but a correction can turn a correct prediction wrong.
In the official implementation of energy-based concept bottleneck models (ECBM), the second intervention round predicts
the label from the concepts alone, discarding the image evidence, and leaves unverified concepts unchanged.

GA-ECBM keeps the image energies of ECBM and changes two things:

- **Additive concept–label energy.** The neural concept–label energy is replaced by a table,
  `E_global(c, y) = -(b_y + Σ_j θ_j(y, c_j))`. Label and concept posteriors given any set of verified concepts are
  then exact and closed-form, so no iterative energy minimization is needed.
- **Gated image evidence.** The image–label energy is multiplied by a learned weight `w(k)` that decreases with the
  number `k` of verified concept groups, so the image evidence is down-weighted instead of discarded.

## Results (test sets, 3 seeds, official ECBM code and configuration)

| Data | Model | Class acc. | Overall concept acc. | Intervention AUC | Harm (%) | Help (%) |
|---|---|---|---|---|---|---|
| CUB | ECBM (official) | 0.806 ± 0.002 | 0.710 ± 0.002 | 0.891 ± 0.008 | 1.744 ± 0.594 | 11.210 ± 0.385 |
| CUB | GA-ECBM | 0.811 ± 0.005 | 0.752 ± 0.003 | **0.911 ± 0.002** | **0.016 ± 0.004** | 10.955 ± 0.415 |
| CelebA | ECBM (official) | 0.353 ± 0.006 | 0.489 ± 0.008 | 0.302 ± 0.066 | 19.072 ± 4.580 | 14.288 ± 2.537 |
| CelebA | GA-ECBM | 0.371 ± 0.006 | 0.494 ± 0.006 | **0.399 ± 0.004** | **0.187 ± 0.083** | 3.490 ± 0.386 |

Intervention AUC: normalized area under the class-accuracy curve as the verified fraction of concept groups goes from
0 to 1. Harm / help: % of test images turned from correct to wrong / wrong to correct, averaged over the intervention
subsets and levels. Gain in intervention AUC (paired bootstrap 95% interval): CUB +0.020 [0.017, 0.023], CelebA
+0.097 [0.086, 0.109]. On CelebA GA-ECBM also corrects fewer wrong predictions than ECBM. Full tables (Macro F1,
every seed, curves per level, the ECBM keep-image control, timing): [`results/test_tables.md`](results/test_tables.md);
ablations and bootstrap intervals: [`results/paper_numbers.json`](results/paper_numbers.json) and the paper.

<p align="center">
<img src="figures/curves.png" alt="Class accuracy against the verified fraction" width="90%"/>
</p>

### When the user answers wrongly

An analysis added after the main test results (Sect. 5.4 of the paper): the same checkpoints are scored again with a
share ρ of the verified groups answered wrongly. Each (image, group) is wrong with probability ρ, drawn once with a fixed
seed (`ga_ecbm.scoring.protocol.noisy_answers`); a wrong group takes the values of another test image whose values of
that group differ (CelebA: the concept is flipped). The answers are the same for both models, every seed and every
subset; accuracy is measured against the true labels. The criteria were written before these runs in
[`results/noise/PLAN.md`](results/noise/PLAN.md).

| Data | Model | Int. AUC | Harm (%) | Help (%) | Help − harm | All verified |
|---|---|---|---|---|---|---|
| CUB | ECBM (official) | 0.891 / 0.868 / 0.836 | 1.74 / 2.93 / 5.13 | **11.21** / 9.98 / 8.58 | 9.47 / 7.05 / 3.45 | 0.993 / 0.960 / 0.885 |
| CUB | GA-ECBM | **0.911 / 0.902 / 0.892** | **0.02 / 0.09 / 0.22** | 10.96 / **10.14 / 9.18** | **10.94 / 10.05 / 8.95** | **0.999 / 0.995 / 0.984** |
| CelebA | ECBM (official) | 0.302 / 0.238 / 0.188 | 19.07 / 22.66 / 25.52 | **14.29 / 10.28 / 7.33** | −4.78 / −12.37 / −18.19 | 0.388 / 0.243 / 0.145 |
| CelebA | GA-ECBM | **0.399 / 0.392 / 0.384** | **0.19 / 0.53 / 1.06** | 3.49 / 2.99 / 2.61 | **3.30 / 2.46 / 1.55** | **0.438 / 0.420 / 0.402** |

Each cell: ρ = 0 / 0.1 / 0.2, mean of three seeds. Help − harm (points) is the mean change in class accuracy; All
verified is the class accuracy with every concept group verified. GA-ECBM kept its advantage at both rates on both
datasets, with a higher intervention AUC and lower harm in all three seeds, and lost less intervention AUC than ECBM; its
own harm still rises with ρ. On CelebA, ECBM still corrects more wrong predictions, but turns even more correct ones
wrong. The errors are random, not tied to difficult images. Every number, per seed and
per level: [`results/noise/noise_test.md`](results/noise/noise_test.md) (validation:
[`noise_val.md`](results/noise/noise_val.md)).

### Comparison with CBM and CEM (CelebA)

Added after the results above (Sect. 5.5 of the paper), with criteria written before the runs in
[`results/baselines/PLAN.md`](results/baselines/PLAN.md). CBM and CEM use the head and loss settings of the official CEM
CelebA configuration and are trained with ECBM's backbone, optimizer and data code (ResNet-101, 300 epochs); without
intervention their class accuracy is 0.314 and 0.372 (GA-ECBM 0.371). They are intervened on as in the CEM code: the
verified probabilities are set to the answers and the label is recomputed in one pass. Wrong answers as above.

| Model | Int. AUC | Harm (%) | Help − harm | All verified |
|---|---|---|---|---|
| ECBM (keep-image) | 0.403 / 0.351 / 0.311 | 7.48 / 10.39 / 12.69 | 6.25 / 0.02 / −4.63 | 0.502 / 0.380 / 0.296 |
| CBM | 0.435 / 0.340 / 0.264 | 0.19 / 7.36 / 13.10 | **14.26** / 2.98 / −5.83 | 0.578 / 0.366 / 0.215 |
| CEM | **0.490 / 0.433** / 0.381 | **0.02** / 4.03 / 7.80 | 13.91 / **7.17** / 0.97 | **0.635 / 0.503** / 0.384 |
| GA-ECBM | 0.399 / 0.392 / **0.384** | 0.19 / **0.53 / 1.06** | 3.30 / 2.46 / **1.55** | 0.438 / 0.420 / **0.402** |

Each cell: ρ = 0 / 0.1 / 0.2, mean of three seeds; bold: best at that ρ. With correct answers, CBM and CEM gain more
from interventions than GA-ECBM; with wrong answers, GA-ECBM turns the fewest correct predictions wrong. CBM and CEM
were not run on CUB. Every number, per seed and per level:
[`results/baselines/baselines_test.md`](results/baselines/baselines_test.md) (validation:
[`baselines_val.md`](results/baselines/baselines_val.md)).

## Repository layout

| path | content |
|---|---|
| [`ga_ecbm/model.py`](ga_ecbm/model.py) | `GAECBM` (subclass of the official `ECBM`): additive table, gate, exact posterior and MAP decoding; `ga_losses` |
| [`ga_ecbm/variants.py`](ga_ecbm/variants.py), [`ga_ecbm/litmodels.py`](ga_ecbm/litmodels.py) | models of the study and the LightningModules the patched `main.py` builds |
| [`ga_ecbm/baselines.py`](ga_ecbm/baselines.py) | CBM and CEM on the official backbone, for the additional comparison of `results/baselines/PLAN.md` |
| [`ga_ecbm/official/`](ga_ecbm/official) | exact-string patch of the official clone, runtime shims (`python -m ga_ecbm.official.compat main.py ...`) |
| [`ga_ecbm/datasets/`](ga_ecbm/datasets) | CUB-200-2011 download and checks; CelebA folder with only the images the official code draws |
| [`ga_ecbm/scoring/`](ga_ecbm/scoring) | shared intervention protocol, official ECBM gradient inference, GA-ECBM closed form, metrics |
| [`ga_ecbm/pipeline/`](ga_ecbm/pipeline) | job list and stages, training one job, running a stage on all GPUs, timing |
| [`ga_ecbm/analysis/`](ga_ecbm/analysis) | collection of scores, qualitative cases, the paper's figures, numbers and tables |
| [`scripts/vast/`](scripts/vast) | data bundle, rental, upload, monitoring and download for Vast.ai instances |
| [`tests/`](tests) | CPU tests (pytest): no training, no download, no GPU |
| [`results/`](results) | scores of every run (test and validation), per-case predictions, tables and numbers of the paper; `results/noise/`: the analysis with wrong answers |
| [`paper/`](paper) | LaTeX source (LNCS), figures and PDF |
| [`kaggle/`](kaggle) | earlier 100-epoch FP16 runs on Kaggle (CUB only; not reported in the paper), see [`kaggle/README.md`](kaggle/README.md) |

## Models

| variant | model | role |
|---|---|---|
| `ecbm` | official `LitModel`, not modified | baseline |
| `ga` | GA-ECBM: additive table, exact posterior, gate `w(k)`, losses L_post + L_int + L_mono | proposed model |
| `ga_unit_gate` | GA-ECBM with `w(k) = 1` | ablation: the gate |
| `ga_base_only` | additive table and exact posterior, official 3 : 1 : 1 loss only, no gate | ablation: structure alone |
| `ecbm_clean_targets` | official ECBM; `cy_augment` perturbs a copy of the concepts (CUB only) | control: the official code writes the perturbation into the batch |
| `cbm`, `cem` | joint CBM; CEM with training interventions (`ga_ecbm/baselines.py`) | additional comparison on CelebA (Sect. 5.5 of the paper, `results/baselines/PLAN.md`) |

Gate initialization: CUB −3.1 (`w(28) ≈ 0.29`), CelebA −1.4 (`w(6) ≈ 0.27`). Scoring variants (same weights,
inference only): ECBM `official` (round 2 with weights 0 : 0 : 3, as `GradientInference.run_optim`) and `keep_image`
(round 2 with 1 : 1 : 3, our control); GA-ECBM `posterior`, `map` (joint MAP decision) and `gate_off` (`w(k) = 1`);
CBM / CEM `replace` (verified concepts set to the answers, label recomputed).

## Installation

The experiments ran on RTX 3090 GPUs with Python 3.11, PyTorch 2.5.1 (CUDA 12.4), PyTorch Lightning 1.6.4 and the
package versions in [`requirements.txt`](requirements.txt) (`results/runs/versions.json`).

```bash
git clone https://github.com/LeNhatHuy-CS/GA-ECBM.git && cd GA-ECBM
python3.11 -m venv .venv && source .venv/bin/activate  # Python 3.10-3.12
python -m pip install "pip<24.1"                       # newer pip rejects the metadata of pytorch-lightning 1.6.4
pip install torch==2.5.1 torchvision==0.20.1           # choose the build for your CUDA version on pytorch.org
pip install -r requirements.txt
pip install --no-deps pytorch-lightning==1.6.4         # as the official code; its own pins do not install on 3.11

# working folder (any path): the official ECBM code at the commit of the paper, then the data and the runs
export WORK=$HOME/ga_ecbm_work
git clone https://github.com/xmed-lab/ECBM.git $WORK/ECBM && git -C $WORK/ECBM checkout d38c43a

python -m pytest tests --official $WORK/ECBM           # CPU tests, about 10-30 s
```

Run every command from the repository root, with `WORK` set as above. `ECBM_OFFICIAL=$WORK/ECBM python -m pytest`
also works; without the clone, the 12 tests that need it are skipped.

The tests copy and patch the clone in a temporary folder, replace the ResNet-101 backbone by a tiny layer, and check
the patch, the closed-form posterior against brute-force enumeration, equality with the Kaggle implementation, each
ablation switch, the CelebA split, the official ECBM inference against the Kaggle score notebook, an end-to-end scoring
run on a fake CelebA folder, and the bookkeeping of the scoring stage.

## Reproducing the paper

### Tables and figures from the saved results (CPU)

```bash
pip install matplotlib pillow
python -m ga_ecbm.analysis.result_tables          # results/test_tables.md
python -m ga_ecbm.analysis.paper_figures          # paper/figures/{curves,harm_help,ablation,speed_gate}.pdf, results/paper_numbers.json
python -m ga_ecbm.analysis.collect --split test   # per-run table and the criteria fixed before the runs
python -m ga_ecbm.analysis.paper_cases --bundle $WORK    # paper/figures/cases.pdf, results/paper_cases.json
python -m ga_ecbm.analysis.noise_tables --split test --figure paper/figures/noise.pdf   # results/noise/noise_test.{md,json}
python -m ga_ecbm.analysis.baseline_tables --split test --figure paper/figures/cbm_cem.pdf   # results/baselines/baselines_test.{md,json}
```

`paper_cases` draws CUB images and reads class and concept names, so it needs the official clone and the data
prepared as in the next section (`$WORK/ECBM`, `$WORK/data`); the other commands need only this repository.

`results/runs/<job>/` holds, for every trained job, `score_test_<variant>.json` and `score_val.json` (accuracy
without intervention, the intervention curve, harm and help per subset), `cases_<split>_<variant>.npz` (predictions per
case and subset, for the paired bootstrap), `bench_speed.json`, `job_config.json` and `train_done.json`;
`energies_test.npz` (image energies, table, gate) is kept for the two seed-42 GA-ECBM runs used for the qualitative
cases. Model weights are not included. `results/noise/runs/<job>/` holds the scores with wrong answers,
`score_<split>_noise<10|20>_<variant>.json`; their per-case files are not included (about 46 MB), but the wrong answers
are deterministic, so scoring again reproduces them.

### Training and scoring

Everything follows the official configuration ([xmed-lab/ECBM](https://github.com/xmed-lab/ECBM), commit `d38c43a`):
300 epochs, FP32, SGD lr 0.01 / momentum 0.9 / weight decay 4e-5, ReduceLROnPlateau, loss weights 3 : 1 : 1,
CUB 299 px batch 64, CelebA 64 px batch 512, last-epoch checkpoint; seeds 42, 123 and 2026. Each job is the official
`main.py` with `repro_variant` set, run by `ga_ecbm.pipeline.run_job`:

```bash
# official code and data, once
python -m ga_ecbm.official.patch --repo $WORK/ECBM --reset                       # edits listed in the module docstring
python -m ga_ecbm.datasets.prepare_cub --data $WORK/data --repo $WORK/ECBM       # downloads CUB (~1.2 GB, CodaLab)
pip install kaggle                                                               # CelebA: Kaggle account + API token
kaggle datasets download -d jessicali9530/celeba-dataset -p $WORK                # ~1.4 GB
python -m ga_ecbm.datasets.prepare_celeba --zip $WORK/celeba-dataset.zip --out $WORK/data/celeba_root --repo $WORK/ECBM

# training and scoring
python -m ga_ecbm.pipeline.jobs                                                  # stages, jobs, estimated GPU hours
python -m ga_ecbm.pipeline.run_stage 1 --work $WORK                              # smoke test (1-3 epochs per job)
python -m ga_ecbm.pipeline.run_stage 2 --work $WORK                              # train a stage on all GPUs, then score val
python -m ga_ecbm.pipeline.status --work $WORK                                   # epochs, s/epoch, last validation numbers
ALLOW_TEST_SCORING=1 python -m ga_ecbm.pipeline.score_stage test --work $WORK    # test split, from the trained weights
python -m ga_ecbm.analysis.collect --runs $WORK/runs --split test
python -m ga_ecbm.pipeline.score_stage noise_val --work $WORK                     # wrong answers, rho 0.1 and 0.2
ALLOW_TEST_SCORING=1 python -m ga_ecbm.pipeline.score_stage noise_test --work $WORK
python -m ga_ecbm.pipeline.run_stage 4 --work $WORK                               # CBM / CEM on CelebA (4s: smoke test)
python -m ga_ecbm.pipeline.score_stage extra_val --work $WORK                     # results/baselines/PLAN.md
ALLOW_TEST_SCORING=1 python -m ga_ecbm.pipeline.score_stage extra_test --work $WORK
```

`$WORK` is laid out as in `ga_ecbm/pipeline/workspace.py`: `ECBM/` (patched clone), `data/CUB/`,
`data/celeba_root/`, `runs/<job>/`. The ResNet-101 ImageNet weights are downloaded by torchvision on first use. A CUB
job takes about 5-7 h on one RTX 3090 (`python -m ga_ecbm.pipeline.jobs` lists the estimates). Stages: 1 smoke test; 2
GA-ECBM × 3 seeds and ECBM seed 42 on both datasets; 3a–3c ECBM seeds 123 / 2026, the ablations and ECBM clean
targets; `test` scores every trained job on the test split (scoring only, with `ALLOW_TEST_SCORING=1`). The test split
was scored once, after the validation runs, with the criteria fixed before; the stage `noise_test` scored it again
later for the analysis with wrong answers, under its own criteria (`results/noise/PLAN.md`). Stage 4 trains CBM and
CEM on CelebA, and `extra_val` / `extra_test` score them, and ECBM (keep-image) with wrong answers, for the comparison
added after the paper's main results (Sect. 5.5, `results/baselines/PLAN.md`).

Both models are scored on the same cases and the same verified-concept subsets: CUB 28 concept groups, ratios 0, 0.1,
…, 1, five random subsets per ratio (47 subsets); CelebA 6 concepts, all 64 subsets.

### On rented GPUs (Vast.ai)

[`scripts/vast/`](scripts/vast) runs the stages on Vast.ai instances. Everything is prepared locally once, so that an
instance only installs what it is given, checks it and trains; `ROOT` (default: the folder that holds the repository)
contains `vast_bundle/` and `vast_runs/`.

```bash
bash scripts/vast/build_bundle.sh          # ROOT/vast_bundle: official clone, CUB, CelebA subset, weights, Linux wheels, tests
bash scripts/vast/rehearse.sh              # optional: same Docker image locally (no GPU, PyPI blocked)
bash scripts/vast/vast.sh offers 4         # fitting offers, cheapest first (no cost)
bash scripts/vast/vast.sh create OFFER 2   # rent for stage 2; refused above the budget (BUDGET, default 30 USD)
bash scripts/vast/launch.sh HOST PORT 2    # upload, then scripts/vast/start.sh 2 on the instance
bash scripts/vast/status.sh HOST PORT      # log, epochs, last validation numbers, GPUs
bash scripts/vast/pull.sh HOST PORT        # results to ROOT/vast_runs (no checkpoints)
bash scripts/vast/vast.sh destroy ID       # billing stops
```

`start.sh` installs the packages from the uploaded wheels, patches the clone, checks the weights, CUB and the CelebA
draw, runs the tests, records versions and hardware, then runs the stage; interrupted jobs resume from
`exp/last.ckpt`. `autopull.sh` waits for the end of a stage, pulls and checks every output, then destroys (or stops)
the instance.

## Differences from the official run

| what | why |
|---|---|
| CelebA: `seed_everything(run seed)` after the data split | `data/celeba.py` calls `seed_everything(42)` after `main.py` sets the seed, so every CelebA seed would be the same run. The split stays the official seed-42 split |
| `use_deterministic_algorithms(True)` → `warn_only=True` (shim) | CelebA's config enables strict mode, which raises on CUDA for the backward of ResNet's AdaptiveAvgPool2d |
| CelebA annotations rebuilt from the Kaggle CSV mirror, md5 check skipped | identities are not in the mirror and are not used by the official CelebA configuration (labels are the binary code of 8 attributes) |
| `save_top_k` 5 → 1, learning rate logged, `trainer.test` only with `ECBM_RUN_TEST=1` | disk; the test split is scored separately |
| scoring runs the backbone once per split; ECBM chunks = official batches; cap of 10,000 steps per optimisation | same computation as `GradientInference.py`, which reruns the backbone at every step; the cap is reported |
| label loss indexes the energy by the label (shim) | same values and gradients as the official lookup, bit for bit (tested), without its slow Python loop |
| resume does not restore the random state (PyTorch Lightning 1.6.4) | an interrupted run continues with a different random stream |

## Citation

```bibtex
@misc{gaecbm2026,
  title  = {{GA-ECBM}: Gated Additive Energy-Based Concept Bottleneck Models for Reliable Concept Interventions},
  author = {Nguyen, Thanh Phong and Le, Nhat Huy and Pham, Van Huy},
  year   = {2026},
  note   = {Under submission}
}
```

## Acknowledgements and license

GA-ECBM runs inside the official ECBM implementation ([xmed-lab/ECBM](https://github.com/xmed-lab/ECBM), MIT);
see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). This repository is released under the [MIT License](LICENSE).
