"""Every run of the paper, and the stages (one rented machine each) in which they ran.

Job name: <dataset>_<variant>_s<seed>, dataset "cub" or "cel" (CelebA). Smoke jobs (stage 1) start with "smoke_".
Hours per job (training 300 epochs + scoring on validation), measured on RTX 3090 GPUs in FP32 (with the label-loss
shim of ga_ecbm.official.compat), four jobs sharing one 4-GPU machine:
  CUB ECBM: 310 min of training + 57 min per ECBM scoring variant on the validation split (gradient inference);
  CUB GA-ECBM: 285-287 min (its scoring takes a minute);
  CelebA ECBM: 55 min; CelebA GA-ECBM: 48-50 min; CelebA CBM / CEM (stage 4, not run yet): estimated as GA-ECBM.
python -m ga_ecbm.pipeline.run_stage N --dry-run prints the makespan and cost of a stage.

python -m ga_ecbm.pipeline.jobs     lists the stages
"""
from dataclasses import dataclass, field

from ga_ecbm.variants import expand

SEEDS = (42, 123, 2026)
DATASETS = {"cub": "cub", "cel": "celeba"}
HOURS = {("cub", "ecbm"): 7.1, ("cub", "ga"): 4.9, ("celeba", "ecbm"): 0.95, ("celeba", "ga"): 0.85,
         ("celeba", "cbm"): 0.85}
# inference-only variants scored for every run of a kind (ga_ecbm.scoring)
SCORE_VARIANTS = {"ecbm": ("official", "keep_image"), "ga": ("posterior", "map", "gate_off"), "cbm": ("replace",)}


@dataclass(frozen=True)
class Job:
    name: str
    dataset: str                 # "cub" | "celeba"
    variant: str                 # key of ga_ecbm.variants.VARIANTS
    seed: int
    epochs: tuple = (300,)       # several values = train, then resume to the next value (resume check)
    trainer: tuple = ()          # extra Trainer args for smoke jobs, e.g. (("limit_train_batches", 5),)
    score_limit: int = None      # score only the first N validation cases (smoke)
    hours: float = None
    score_variants: tuple = field(default=None)

    @property
    def kind(self):
        return expand(self.variant)["kind"]

    @property
    def variants_to_score(self):
        return self.score_variants or SCORE_VARIANTS[self.kind]

    @property
    def est_hours(self):
        return self.hours if self.hours is not None else HOURS[(self.dataset, self.kind)]


def job(short, variant, seed, **extra):
    return Job(name=f"{short}_{variant}_s{seed}", dataset=DATASETS[short], variant=variant, seed=seed, **extra)


def runs(short, variant, seeds=SEEDS):
    return [job(short, variant, s) for s in seeds]


LIMITED = (("limit_train_batches", 5), ("limit_val_batches", 2))
SMOKE = [
    # full epochs: s/epoch for the estimates; GA also checks resume (2 epochs, then a second process resumes to 3)
    Job("smoke_cub_ecbm", "cub", "ecbm", 42, epochs=(2,), score_limit=128, hours=0.15),
    Job("smoke_cub_ga", "cub", "ga", 42, epochs=(2, 3), score_limit=128, hours=0.15),
    Job("smoke_cel_ecbm", "celeba", "ecbm", 42, epochs=(2,), score_limit=512, hours=0.05),
    Job("smoke_cel_ga", "celeba", "ga", 42, epochs=(2,), score_limit=512, hours=0.05),
    # every other variant: a few batches, to check that it builds, trains, saves and scores
    *[Job(f"smoke_{s}_{v}", DATASETS[s], v, 42, epochs=(1,), trainer=LIMITED, score_limit=64, hours=0.03)
      for s, v in (("cub", "ecbm_clean_targets"), ("cub", "ga_base_only"), ("cub", "ga_unit_gate"),
                   ("cel", "ga_base_only"), ("cel", "ga_unit_gate"))],
]

STAGES = {
    # one rental each (rent -> launch -> pull -> Destroy)
    "1": SMOKE,                                                            # 1x RTX 3090
    # GA-ECBM x 3 seeds and ECBM seed 42 (reproduction check against the ECBM paper), both datasets
    "2": runs("cel", "ga") + [job("cel", "ecbm", 42)] + runs("cub", "ga") + [job("cub", "ecbm", 42)],
    # ECBM clean targets on CUB (one GPU) and every remaining CelebA job (the other GPU). ECBM clean targets exists
    # only on CUB: on CelebA the float concepts are copied by .long(), so it would be the official ECBM
    "3a": [job("cub", "ecbm_clean_targets", 42)] + runs("cel", "ecbm", (123, 2026)) + runs("cel", "ga_unit_gate")
          + runs("cel", "ga_base_only"),
    # the remaining CUB jobs: ECBM seeds 123 / 2026 and seed 42 of the two GA-ECBM ablations
    "3b": runs("cub", "ecbm", (123, 2026)) + [job("cub", "ga_unit_gate", 42), job("cub", "ga_base_only", 42)],
    # seeds 123 / 2026 of the two CUB ablations, so that every ablation has three seeds
    "3c": [job("cub", variant, seed) for variant in ("ga_unit_gate", "ga_base_only") for seed in (123, 2026)],
    # CBM and CEM baselines on CelebA (results/baselines/PLAN.md): a few batches each first (4s, on the same instance),
    # then three seeds each (4)
    "4s": [Job(f"smoke_cel_{v}", "celeba", v, 42, epochs=(1,), trainer=LIMITED, score_limit=64, hours=0.03)
           for v in ("cbm", "cem")],
    "4": runs("cel", "cbm") + runs("cel", "cem"),
}
# GPUs rented per stage (scripts/vast/vast.sh create, scripts/vast/budget.py); stages not listed: 4
STAGE_GPUS = {"1": 1, "3a": 2, "test": 2, "noise_val": 2, "noise_test": 2, "4s": 2, "4": 2, "extra_val": 2,
              "extra_test": 2}
SETUP_HOURS = 0.4           # per rental: push (~1.4 GB), packages, checks, then pull and Destroy
ALL = {j.name: j for jobs in STAGES.values() for j in jobs}
assert len(ALL) == sum(len(jobs) for jobs in STAGES.values()), "job names must be unique"


def get(name):
    if name not in ALL:
        raise SystemExit(f"unknown job {name!r}; see python -m ga_ecbm.pipeline.jobs")
    return ALL[name]


# ---------------------------------------------------------------- scoring-only stages (score_stage)
# No training: every scoring variant of the listed trained jobs on one split, one task per (job, variant), so that
# the slow ECBM variants run on different GPUs. The weights are copied up first (scripts/vast/push_runs.sh). "bench"
# jobs are also timed by bench_speed (inference time per image, on validation images: timing only, no metric).
# Noise stages: the verifier answers a fraction of the verified groups wrongly (protocol.noisy_answers), at each rate
# of "noise", for ECBM (official) and GA-ECBM (posterior; gate_off, descriptive) of the three seeds; one task per
# (job, rate). Their criteria were written down before they ran: results/noise/PLAN.md.
TRAINED = [j.name for stage in ("2", "3a", "3b", "3c") for j in STAGES[stage]]
BASELINE_JOBS = [j.name for j in STAGES["4"]]
NOISE_JOBS = [f"{short}_{kind}_s{seed}" for short in ("cub", "cel") for kind in ("ecbm", "ga") for seed in SEEDS]
NOISE_RATES = (0.1, 0.2)
NOISE_VARIANTS = {"ecbm": ("official",), "ga": ("posterior", "gate_off")}
SCORE_STAGES = {
    "test": {"split": "test", "jobs": TRAINED,
             "bench": ["cub_ga_s42", "cub_ecbm_s42", "cel_ga_s42", "cel_ecbm_s42"]},
    "noise_val": {"split": "val", "jobs": NOISE_JOBS, "noise": NOISE_RATES, "variants": NOISE_VARIANTS},
    "noise_test": {"split": "test", "jobs": NOISE_JOBS, "noise": NOISE_RATES, "variants": NOISE_VARIANTS},
}
# results/baselines/PLAN.md: the CBM / CEM baselines without and with wrong answers, and ECBM (keep-image) of the
# three CelebA seeds with wrong answers (its scores without them exist already and are not overwritten). A stage
# with "parts" runs every part with its own jobs, rates and variants; "jobs" lists them all (push_runs.sh).
KEEP_IMAGE_JOBS = [f"cel_ecbm_s{seed}" for seed in SEEDS]
EXTRA_PARTS = ({"jobs": BASELINE_JOBS, "noise": (0.0,) + NOISE_RATES, "variants": {"cbm": ("replace",)}},
               {"jobs": KEEP_IMAGE_JOBS, "noise": NOISE_RATES, "variants": {"ecbm": ("keep_image",)}})
for _split in ("val", "test"):
    SCORE_STAGES[f"extra_{_split}"] = {"split": _split, "jobs": BASELINE_JOBS + KEEP_IMAGE_JOBS, "parts": EXTRA_PARTS}
# hours of one scoring variant on one GPU: validation times (ECBM CUB 57 min per variant on 1,198 images, CelebA
# 2.5 min on 1,689; GA under a minute plus the backbone pass) scaled by the number of cases (CUB test 5,794, CelebA
# test 3,376)
SCORE_HOURS = {("cub", "ecbm"): 4.7, ("celeba", "ecbm"): 0.1, ("cub", "ga"): 0.05, ("celeba", "ga"): 0.05,
               ("celeba", "cbm"): 0.05}
# measured on the test stage (2 x RTX 3090, 4 tasks per GPU): 259-265 min per CUB ECBM variant, so tasks sharing a
# GPU did not slow each other down; CelebA ECBM about 5 min
CASES = {("cub", "val"): 1198, ("cub", "test"): 5794, ("celeba", "val"): 1689, ("celeba", "test"): 3376}
BENCH_HOURS = 0.2


@dataclass(frozen=True)
class ScoreTask:
    job: Job
    variants: tuple       # scoring variants run by one process, or ("bench",) for bench_speed
    hours: float
    noise: float = 0.0    # fraction of the verified groups answered wrongly (noise stages)

    @property
    def label(self):
        """Variants, and the noise rate if any: part of the task name and of its console output file."""
        return "+".join(self.variants) + (f"@noise{round(self.noise * 100):02d}" if self.noise else "")

    @property
    def name(self):
        return f"{self.job.name}:{self.label}"


def score_tasks(stage):
    """Tasks of a scoring stage. ECBM: one task per variant (each takes hours on CUB, so they go to different GPUs);
    GA-ECBM: one task for all its variants (closed form, minutes; the backbone pass is shared). Noise stages: the same
    for every rate of spec["noise"], with the variants of spec["variants"]. A stage with "parts" does this for each
    part (its own jobs, rates and variants)."""
    spec = SCORE_STAGES[stage]
    tasks = []
    for part in spec.get("parts", (spec,)):
        for noise in part.get("noise", (0.0,)):
            for name in part["jobs"]:
                job = get(name)
                hours = (SCORE_HOURS[(job.dataset, job.kind)] * CASES[(job.dataset, spec["split"])]
                         / CASES[(job.dataset, "test")])
                variants = part.get("variants", {}).get(job.kind, job.variants_to_score)
                if job.kind == "ecbm":
                    tasks += [ScoreTask(job, (variant,), hours, noise) for variant in variants]
                else:
                    tasks.append(ScoreTask(job, tuple(variants), hours, noise))
    return tasks + [ScoreTask(get(name), ("bench",), BENCH_HOURS) for name in spec.get("bench", [])]


def score_outputs(stage):
    """{job name: [file names]} that the tasks of a scoring stage leave in runs/<job>/ (scripts/vast/check_pull.py
    checks them after the pull): per variant score_<split>_<variant>.json and cases_<split>_<variant>.npz,
    energies_<split>.npz for GA-ECBM, bench_speed.json for the timed jobs. With noise the split part is
    <split>_noise<percent> and no energies are written."""
    split = SCORE_STAGES[stage]["split"]
    expected = {}
    for task in score_tasks(stage):
        files = expected.setdefault(task.job.name, [])
        if task.variants == ("bench",):
            files.append("bench_speed.json")
            continue
        tag = f"{split}_noise{round(task.noise * 100):02d}" if task.noise else split
        for variant in task.variants:
            files += [f"score_{tag}_{variant}.json", f"cases_{tag}_{variant}.npz"]
        if task.job.kind == "ga" and not task.noise:
            files.append(f"energies_{split}.npz")
    return expected


def stage_hours(stage):
    """Estimated hours of every unit of work of a stage (training job or scoring task), for the budget check."""
    if stage in SCORE_STAGES:
        return [task.hours for task in score_tasks(stage)]
    return [job.est_hours for job in STAGES[stage]]


def main():
    for stage in SCORE_STAGES:
        hours = stage_hours(stage)
        print(f"scoring stage {stage}: {len(hours)} tasks, {sum(hours):.1f} GPU-hours")
    for stage, stage_jobs in STAGES.items():
        hours = sum(j.est_hours for j in stage_jobs)
        print(f"stage {stage}: {len(stage_jobs)} jobs, {hours:.1f} GPU-hours")
        for j in stage_jobs:
            print(f"   {j.name:32s} {j.dataset:6s} {j.variant:20s} seed {j.seed:<5d} epochs {j.epochs} "
                  f"~{j.est_hours:.2f} h | score {','.join(j.variants_to_score)}")


if __name__ == "__main__":
    main()
