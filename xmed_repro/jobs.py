"""Every run of the reproduction, and the stages in which they are rented.

Job name: <dataset>_<variant>_s<seed>, dataset "cub" or "cel" (CelebA). Smoke jobs (stage 1) start with "smoke_".
Hours per job (training 300 epochs + scoring on validation), measured on stage 1 (30/11, one RTX 3090, FP32, with
compat shim 4 = label loss without the slow lookup):
  CUB ECBM 65.5 s/epoch (105 s with the official lookup) -> 5.5 h, + about 0.6 h of scoring (gradient inference of
  official + keep_image on 1,198 val images); GA about 4 s/epoch faster, its scoring takes a minute;
  CelebA ECBM 9.7 s/epoch (about 100 s with the official lookup) -> 0.8 h; GA a little faster.
  +10 % for four jobs sharing the CPUs of a 4-GPU machine. run_stage.py --dry-run prints the makespan and cost
  (with SETUP_HOURS per rental).
Stage 2 (30/11, 4x 3090, four jobs at once) measured: CUB GA 285-287 min, CUB ECBM 422 min (310 min training +
57 min per ECBM scoring variant on val: gradient inference is slower than estimated), CelebA GA 48-50 min,
CelebA ECBM 55 min; HOURS below are these numbers.

python jobs.py            lists the stages
"""
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "overlay"))
from repro_variants import expand  # noqa: E402

SEEDS = (42, 123, 2026)
DATASETS = {"cub": "cub", "cel": "celeba"}
HOURS = {("cub", "ecbm"): 7.1, ("cub", "ga"): 4.9, ("celeba", "ecbm"): 0.95, ("celeba", "ga"): 0.85}
# round 7 ("ga_r7") is a "ga" kind: one more pass of the head per step, a few % slower
# inference-only variants scored for every run of a kind (score.py)
SCORE_VARIANTS = {"ecbm": ("official", "keep_image"), "ga": ("posterior", "map", "gate_off")}


@dataclass(frozen=True)
class Job:
    name: str
    dataset: str                 # "cub" | "celeba"
    variant: str                 # key of overlay/repro_variants.py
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
                   ("cel", "ga_base_only"), ("cel", "ga_unit_gate"), ("cel", "ga_fixed_init"), ("cel", "ga_no_mono"))],
]

STAGES = {
    # one rental each (rent -> launch -> pull -> Destroy); the only decision point is after stage 2
    "1": SMOKE,                                                            # 1x RTX 3090
    # GA first; ECBM seed 42 is the reproduction gate (compare with the paper before renting stage 3)
    "2": runs("cel", "ga") + [job("cel", "ecbm", 42)] + runs("cub", "ga") + [job("cub", "ecbm", 42)],
    # stage 3a: ECBM_clean_targets on CUB (one GPU) and every CelebA job (the other GPU). ECBM_clean_targets exists
    # only on CUB: on CelebA the float concepts are copied by .long(), so it would be the official ECBM
    "3a": [job("cub", "ecbm_clean_targets", 42)] + runs("cel", "ecbm", (123, 2026)) + runs("cel", "ga_unit_gate")
          + runs("cel", "ga_base_only"),
    # stage 3b: the remaining CUB jobs, ECBM seeds 123 / 2026 and the two GA ablations
    "3b": runs("cub", "ecbm", (123, 2026)) + [job("cub", "ga_unit_gate", 42), job("cub", "ga_base_only", 42)],
    # stage 3c (Plan C, 10/12/2026): seeds 123 / 2026 of the two CUB GA ablations, so that every ablation has 3 seeds
    # (stage 3b had seed 42 only, the weakest GA seed). 4 jobs on 4x 3090, one per GPU, validation only
    "3c": [job("cub", variant, seed) for variant in ("ga_unit_gate", "ga_base_only") for seed in (123, 2026)],
    # Kaggle screening of round 7 (05/12/2026, validation only, decides whether stage 4 is rented). Seed 42, Additive
    # ECBM as trained before ("ga") against round 7 ("ga_r7"), same code. CUB: 100 epochs in FP16 (fits one 12 h Kaggle
    # session on a T4; the Kaggle CUB notebooks of 11/2026 used the same); CelebA: the official 300 epochs, FP32.
    "kg": [Job("kg_cub_ga_s42", "cub", "ga", 42, epochs=(100,), trainer=(("precision", 16),), hours=6.0),
           Job("kg_cub_ga_r7_s42", "cub", "ga_r7", 42, epochs=(100,), trainer=(("precision", 16),), hours=6.0),
           Job("kg_cel_ga_s42", "celeba", "ga", 42, hours=3.5),
           Job("kg_cel_ga_r7_s42", "celeba", "ga_r7", 42, hours=3.5)],
    # second screening (06/12/2026, validation only): round 7g. CUB seed 42 against kg_cub_ga_s42 above; CelebA seed
    # 123 for both (on CelebA ga_r7g computes what ga_r7 computes, so kg_cel_ga_r7_s42 is its seed 42)
    "kg2": [Job("kg_cub_ga_r7g_s42", "cub", "ga_r7g", 42, epochs=(100,), trainer=(("precision", 16),), hours=6.0),
            Job("kg_cel_ga_s123", "celeba", "ga", 123, hours=3.5),
            Job("kg_cel_ga_r7g_s123", "celeba", "ga_r7g", 123, hours=3.5)],
    # quick early-stop check (06/12/2026, validation only): CUB 20 epochs, both models; only used to stop kg2 early
    "kg3": [Job("kg_cub_ga_e20_s42", "cub", "ga", 42, epochs=(20,), trainer=(("precision", 16),), hours=1.2),
            Job("kg_cub_ga_r7g_e20_s42", "cub", "ga_r7g", 42, epochs=(20,), trainer=(("precision", 16),), hours=1.2)],
    # rental after a passed screening: round 7 x 3 seeds, both datasets (official config). The missing ECBM seeds
    # 123 / 2026 are jobs of stage 3b (never rented: round 7 did not pass the screening, 06/12/2026)
    "4": runs("cub", "ga_r7") + runs("cel", "ga_r7"),
}
# GPUs rented per stage (mac/vast.sh create, mac/budget.py); stages not listed: 4
STAGE_GPUS = {"1": 1, "3a": 2, "kg": 1, "kg2": 1, "kg3": 1, "test": 2}   # test: 2x 3090, --per-gpu 2 (PLAN_stage3.md)
SETUP_HOURS = 0.4           # per rental: push (~1.4 GB), packages, checks, then pull and Destroy
ALL = {j.name: j for jobs in STAGES.values() for j in jobs}
assert len(ALL) == sum(len(jobs) for jobs in STAGES.values()), "job names must be unique"


def get(name):
    if name not in ALL:
        raise SystemExit(f"unknown job {name!r}; see python jobs.py")
    return ALL[name]


# ---------------------------------------------------------------- scoring-only stages (score_stage.py)
# No training: every scoring variant of the listed trained jobs on one split, one task per (job, variant), so that
# the slow ECBM variants run on different GPUs. The weights come from the Mac (mac/push_runs.sh). "bench" jobs are
# also timed by bench_speed.py (inference time per image, on validation images: timing only, no metric).
TRAINED = [j.name for stage in ("2", "3a", "3b", "3c") for j in STAGES[stage]]
SCORE_STAGES = {
    "test": {"split": "test", "jobs": TRAINED,
             "bench": ["cub_ga_s42", "cub_ecbm_s42", "cel_ga_s42", "cel_ecbm_s42"]},
}
# hours of one scoring variant on one GPU: validation times of stage 2 (ECBM CUB 57 min per variant on 1,198 images,
# CelebA 2.5 min on 1,689; GA under a minute plus the backbone pass) scaled by the number of cases (CUB test 5,794,
# CelebA test 3,376)
SCORE_HOURS = {("cub", "ecbm"): 4.7, ("celeba", "ecbm"): 0.1, ("cub", "ga"): 0.05, ("celeba", "ga"): 0.05}
BENCH_HOURS = 0.2


@dataclass(frozen=True)
class ScoreTask:
    job: Job
    variants: tuple       # scoring variants of score.py run by one process, or ("bench",) for bench_speed.py
    hours: float

    @property
    def name(self):
        return f"{self.job.name}:{'+'.join(self.variants)}"


def score_tasks(stage):
    """Tasks of a scoring stage. ECBM: one task per variant (each takes hours on CUB, so they go to different GPUs);
    GA-ECBM: one task for all its variants (closed form, minutes; the backbone pass is shared)."""
    spec = SCORE_STAGES[stage]
    tasks = []
    for name in spec["jobs"]:
        job = get(name)
        hours = SCORE_HOURS[(job.dataset, job.kind)]
        if job.kind == "ecbm":
            tasks += [ScoreTask(job, (variant,), hours) for variant in job.variants_to_score]
        else:
            tasks.append(ScoreTask(job, tuple(job.variants_to_score), hours))
    return tasks + [ScoreTask(get(name), ("bench",), BENCH_HOURS) for name in spec.get("bench", [])]


def score_outputs(stage):
    """{job name: [file names]} that the tasks of a scoring stage leave in runs/<job>/ (mac/check_pull.py checks them
    after the pull): per variant score_<split>_<variant>.json and cases_<split>_<variant>.npz, energies_<split>.npz for
    GA-ECBM, bench_speed.json for the timed jobs."""
    split = SCORE_STAGES[stage]["split"]
    expected = {}
    for task in score_tasks(stage):
        files = expected.setdefault(task.job.name, [])
        if task.variants == ("bench",):
            files.append("bench_speed.json")
            continue
        for variant in task.variants:
            files += [f"score_{split}_{variant}.json", f"cases_{split}_{variant}.npz"]
        if task.job.kind == "ga":
            files.append(f"energies_{split}.npz")
    return expected


def stage_hours(stage):
    """Estimated hours of every unit of work of a stage (training job or scoring task), for the budget check."""
    if stage in SCORE_STAGES:
        return [task.hours for task in score_tasks(stage)]
    return [job.est_hours for job in STAGES[stage]]


if __name__ == "__main__":
    for stage in SCORE_STAGES:
        hours = stage_hours(stage)
        print(f"scoring stage {stage}: {len(hours)} tasks, {sum(hours):.1f} GPU-hours")
    for stage, jobs in STAGES.items():
        hours = sum(j.est_hours for j in jobs)
        print(f"stage {stage}: {len(jobs)} jobs, {hours:.1f} GPU-hours")
        for j in jobs:
            print(f"   {j.name:32s} {j.dataset:6s} {j.variant:20s} seed {j.seed:<5d} epochs {j.epochs} "
                  f"~{j.est_hours:.2f} h | score {','.join(j.variants_to_score)}")
