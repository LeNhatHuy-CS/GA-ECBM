# Reproduction with the official ECBM configuration (CUB, CelebA, ablations) on rented GPUs

The Kaggle runs in [`cub/`](../cub) trained for 100 epochs in FP16 on one T4. This folder reruns ECBM and GA-ECBM
with the configuration of the official code ([xmed-lab/ECBM](https://github.com/xmed-lab/ECBM), commit `d38c43a`):
300 epochs, FP32, SGD lr 0.01 / momentum 0.9 / weight decay 4e-5, ReduceLROnPlateau on the training loss,
λ 3 : 1 : 1, CUB 299 px batch 64, CelebA 64 px batch 512 (`CELEBA_CONFIG`), on CUB-200-2011 and CelebA, with three
seeds (42, 123, 2026) and the ablations below. The jobs run on a Vast.ai instance with 4× RTX 3090, one job per GPU.

The official code runs unmodified except for the edits listed under *Differences from the official run*; GA-ECBM and the
ablations are new files copied next to it ([`overlay/`](overlay)).

## Models

| `repro_variant` | model | what it tests |
|---|---|---|
| `ecbm` | official `LitModel`, not modified | reproduction of ECBM |
| `ga` | GA-ECBM (additive E_global, exact posterior, gate w(k), losses L_post + L_int + L_mono) | proposed model |
| `ga_base_only` | additive E_global + exact posterior, official 3 : 1 : 1 loss only, no gate | structure alone, without the added losses |
| `ga_unit_gate` | GA-ECBM with w(k) = 1 | learned down-weighting of the image |
| `ecbm_clean_targets` | official ECBM; `cy_augment` perturbs a copy of the concepts | the official code writes the perturbation into the batch (CUB), so L_xc is trained on perturbed concepts |
| `ga_fixed_init` (optional) | GA-ECBM, gate frozen at its init | |
| `ga_no_mono` (optional) | GA-ECBM without L_mono | |

`ecbm_clean_targets` is run on CUB only: CelebA concepts are float, `.long()` copies them, so on CelebA it is the
official ECBM (checked by the tests). Gate init: CUB −3.1 (w(28) ≈ 0.29, as on Kaggle), CelebA −1.4 (w(6) ≈ 0.27).

## Scoring ([`score.py`](score.py))

Validation split; the test split needs `ALLOW_TEST_SCORING=1` and is scored only after an explicit decision.
Both models are scored on the same cases and the same verified-concept subsets: CUB 28 concept groups, ratios
0, 0.1, …, 1, five random subsets per ratio (the 47 subsets of the Kaggle notebooks); CelebA 6 single concepts, all
64 subsets. Inference-only variants: ECBM `official` (copy of `GradientInference.run_optim`, round 2 with weights
0 : 0 : 3) and `keep_image` (round 2 with 1 : 1 : 3); GA-ECBM `posterior`, `map` (joint MAP decision) and `gate_off`
(w(k) = 1 at inference). Outputs: `score_val.json` (unintervened accuracy, curve, intervention AUC, harm and help
rates) and `cases_val_<variant>.npz` (per case and subset) for the paired statistics.

## Stages

Three rentals, each: rent → `launch.sh` (copy + start) → pull → **Destroy**. Three seeds (42, 123, 2026) for every
model and ablation. Estimates at the prices of 29/11/2026 for verified machines (1× RTX 3090 0.188 USD/h, 4× RTX 3090
0.855 USD/h), with 0.4 h of setup per rental (`python run_stage.py N --dry-run --price P`); stage 1 measures the real
seconds per epoch (`python status.py`) and the estimates of jobs.py are corrected before stage 2.

| stage | machine | jobs | rented | cost |
|---|---|---|---|---|
| 1 | 1× 3090 | smoke test: every variant on both datasets, 2 full epochs for timing, resume check | ~1 h | ~0.2 USD |
| 2 | 4× 3090 | GA-ECBM × 3 seeds and ECBM seed 42 (reproduction gate), CUB and CelebA | ~9.4 h | ~8.0 USD |
| 3 | 4× 3090 | CUB: ECBM seeds 123 and 2026, `ga_base_only`, `ga_unit_gate`, `ecbm_clean_targets` × 3; CelebA: ECBM seeds 123 and 2026, `ga_base_only`, `ga_unit_gate`, `ga_fixed_init`, `ga_no_mono` × 3 (25 jobs) | ~24.8 h | ~21.2 USD |

Total about 29.4 USD. The only decision point is after stage 2.

Before stage 3: `python collect.py` checks the ECBM seed 42 reproduction gate (CUB: concept ≥ 0.971, overall
≥ 0.695, class ≥ 0.800; CelebA within 0.02 of 0.876 / 0.478 / 0.343; the paper reports test numbers) and the
GA-ECBM vs ECBM criteria (intervention AUC +0.02; class −0.5 pt, concept −0.2 pt, overall −1 pt at most).

## Workflow

Everything is prepared on the Mac, once, so that a rented instance only installs what it is given, checks and trains
(nothing is downloaded there: PyPI, CodaLab, GitHub are only fallbacks):

```bash
bash xmed_repro/mac/build_bundle.sh     # ~/Desktop/GA-ECBM/vast_bundle: official code, CUB, CelebA subset, weights,
                                        # Linux wheels (Docker), CPU tests
bash xmed_repro/mac/rehearse.sh         # optional: same Docker image locally (no GPU, PyPI blocked): push + every check
```

CelebA: the official code uses 16,883 of the 202,599 images (`label_dataset_subsample=12`, drawn with
`np.random.choice` after `seed_everything(42)`; train 11,818 / val 1,689 / test 3,376). The bundle keeps the lists of
all images (they choose the 6 + 2 concepts) and only the drawn images, found by calling the official `generate_data`
(184 MB instead of 1.4 GB). On the instance `start.sh` calls it again and stops if the draw or a file differs.

For each stage (each step that rents or destroys is confirmed first):

```bash
bash xmed_repro/mac/vast.sh offers 4                  # 1 GPU for stage 1; cheapest fitting offers (no cost)
bash xmed_repro/mac/vast.sh create OFFER_ID 2         # billing starts; refused if spent + estimate > 30 USD
bash xmed_repro/mac/vast.sh ssh INSTANCE_ID           # -> HOST PORT, once the instance is running
bash xmed_repro/mac/launch.sh HOST PORT 2             # push ~1.55 GB, then start.sh 2 in the background on the instance
bash xmed_repro/mac/status.sh HOST PORT               # log, epochs, s/epoch, last validation numbers, GPUs
bash xmed_repro/mac/pull.sh HOST PORT                 # results to ~/Desktop/GA-ECBM/vast_runs (no .ckpt by default)
python xmed_repro/collect.py                          # table + criteria
bash xmed_repro/mac/vast.sh destroy INSTANCE_ID       # billing stops (Stop would keep billing the disk); ledger
bash xmed_repro/mac/vast.sh budget                    # every rental, spent so far, what is left of the 30 USD
```

`start.sh STAGE` on the instance: installs the packages from the pushed wheels (about 1 min), patches the official clone, checks the weights,
CUB (counts, concept vectors) and CelebA (official draw, sizes), runs the CPU tests, records versions and hardware
(`runs/versions.json`; stops if no GPU, too little `/dev/shm` or disk), then runs `run_stage.py STAGE`. Its log is
`runs/start.log`; `runs/stage<N>.exit` holds the exit code at the end. If a job or the instance stops, run
`launch.sh` again: finished jobs are skipped and interrupted ones resume from `exp/last.ckpt`. The exit file is also
written when a check fails before the stage, so that `mac/autopull.sh` does not wait on an idle instance.

### Test split (scoring-only stage `test`, only after the explicit decision to score the test split)

No training: every trained job of stages 2, 3a, 3b and 3c is scored on the test split from its `final_weights.pt`
(`mac/push_runs.sh` copies them up; `launch.sh` does it for scoring stages), one task per ECBM variant and one per
GA-ECBM job, plus four timing tasks (`bench_speed.py`, validation images only).

```bash
PER_GPU=2 bash xmed_repro/mac/vast.sh create OFFER_ID test   # 2 GPUs; refused if the Vast credit < the upper estimate
START_ENV="ALLOW_TEST_SCORING=1" START_ARGS="--per-gpu 2" bash xmed_repro/mac/launch.sh HOST PORT test
bash xmed_repro/mac/status.sh HOST PORT                      # last progress line of every task ("j/47 subsets done")
AUTO_DESTROY=1 nohup bash xmed_repro/mac/autopull.sh HOST PORT test INSTANCE_ID > vast_runs/autopull_stagetest.log 2>&1 &
python xmed_repro/collect.py --split test                    # table + the criteria fixed before (PLAN_stage3.md)
python xmed_repro/qualitative.py --split test --seed 42      # case kinds A-D, explanations, LaTeX table
```

After the pull, `mac/check_pull.py` checks every output (`score_test_<variant>.json` without case limit,
`cases_test_<variant>.npz`, `energies_test.npz` for GA-ECBM, `bench_speed.json`). `autopull.sh` destroys the
instance only when all of them are there; otherwise it stops it (GPU billing ends, the disk keeps the files). While
waiting it pulls once early if the Vast credit falls below 1 USD.

## Differences from the official run

| what | why |
|---|---|
| CelebA: `seed_everything(run seed)` after the data split | `data/celeba.py` calls `seed_everything(42)` after `main.py` sets the seed and before the model is built, so every CelebA seed is the same run (the ±0.000 of the paper's Table 1). The split stays the official seed-42 split |
| `use_deterministic_algorithms(True)` → `warn_only=True` (shim) | PL 1.6.4's Trainer resets the mode from the config: CUB `null` → off, as officially; CelebA `true` → strict mode raises on CUDA for the backward of ResNet's AdaptiveAvgPool2d |
| CelebA annotations rebuilt from the Kaggle CSV mirror, md5 check skipped | Google Drive quota; identities are not in the mirror and are not used by the official CelebA configuration (labels are the binary code of 8 attributes), so `identity_CelebA.txt` is a placeholder |
| `save_top_k` 5 → 1, LR logged, `trainer.test` only with `ECBM_RUN_TEST=1` | disk; LR drops visible; test split scored separately |
| scoring runs the backbone once per split; ECBM chunks = official batches (64 / 512); cap of 10,000 steps per optimisation | same computation as `GradientInference.py`, which reruns the backbone at every step; the cap is reported in `inference_steps.capped` |
| resume (`resume_from_checkpoint`) does not restore the random state (PL 1.6.4) | an interrupted run continues with a different random stream |

## Files

| file | role |
|---|---|
| [`patch_official.py`](patch_official.py) | exact-string edits of the official clone (each asserted), overlay copy, `REPRO_PATCH.diff` |
| [`overlay/repro_variants.py`](overlay/repro_variants.py) | variants and their switches |
| [`overlay/ga_ecbm_xmed.py`](overlay/ga_ecbm_xmed.py) | GA-ECBM for CUB and CelebA (same as [`cub/ga_ecbm.py`](../cub/ga_ecbm.py) with the default switches) |
| [`overlay/repro_litmodels.py`](overlay/repro_litmodels.py) | factory used by `main.py`, `CleanTargetLitModel`, `GALitModel` |
| [`overlay/compat_run.py`](overlay/compat_run.py) | runs `main.py` after the NumPy / deterministic / CelebA-md5 shims |
| [`jobs.py`](jobs.py) | every job and stage |
| [`run_job.py`](run_job.py), [`run_stage.py`](run_stage.py), [`score.py`](score.py), [`status.py`](status.py), [`collect.py`](collect.py) | train one job, run a stage on all GPUs, score, monitor, collect |
| [`prepare_cub.py`](prepare_cub.py), [`prepare_celeba.py`](prepare_celeba.py) | build (Mac) and check (instance) the data |
| [`start.sh`](start.sh), [`requirements.txt`](requirements.txt) | the one command on the instance: packages, checks, stage |
| [`mac/build_bundle.sh`](mac/build_bundle.sh), [`mac/download_wheels.sh`](mac/download_wheels.sh), [`mac/rehearse.sh`](mac/rehearse.sh) | bundle on the Mac, Linux wheels, local rehearsal in Docker |
| [`mac/vast.sh`](mac/vast.sh), [`mac/budget.py`](mac/budget.py), [`mac/launch.sh`](mac/launch.sh), [`mac/push.sh`](mac/push.sh), [`mac/status.sh`](mac/status.sh), [`mac/pull.sh`](mac/pull.sh) | rent / destroy with a 30 USD budget, copy up and start, follow, copy results down |
| [`score_stage.py`](score_stage.py), [`bench_speed.py`](bench_speed.py), [`macro_f1.py`](macro_f1.py) | scoring-only stage on all GPUs (`--per-gpu N`), inference time per image, Macro F1 |
| [`qualitative.py`](qualitative.py) | Mac: qualitative cases (A–D) and template explanations from `cases_*.npz` + `energies_*.npz` |
| [`mac/push_runs.sh`](mac/push_runs.sh), [`mac/autopull.sh`](mac/autopull.sh), [`mac/check_pull.py`](mac/check_pull.py) | weights up for a scoring stage; pull in the background, check the outputs, then Destroy or Stop |
| [`tests/test_xmed_repro.py`](tests/test_xmed_repro.py) | CPU checks (no training) |
