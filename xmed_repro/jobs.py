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
    # everything else in one rental: ECBM seeds 123 / 2026 and every ablation, 3 seeds. ECBM_clean_targets only on
    # CUB (on CelebA it is the official ECBM: float concepts are copied by .long()); fixed_init / no_mono only on
    # CelebA (they fill GPUs that would otherwise wait for the CUB jobs: about +1 h)
    "3": runs("cub", "ecbm", (123, 2026)) + runs("cub", "ga_base_only") + runs("cub", "ga_unit_gate")
         + runs("cub", "ecbm_clean_targets") + runs("cel", "ecbm", (123, 2026)) + runs("cel", "ga_base_only")
         + runs("cel", "ga_unit_gate") + runs("cel", "ga_fixed_init") + runs("cel", "ga_no_mono"),
}
SETUP_HOURS = 0.4            # per rental: push (~1.4 GB), packages, checks, then pull and Destroy
ALL = {j.name: j for jobs in STAGES.values() for j in jobs}
assert len(ALL) == sum(len(jobs) for jobs in STAGES.values()), "job names must be unique"


def get(name):
    if name not in ALL:
        raise SystemExit(f"unknown job {name!r}; see python jobs.py")
    return ALL[name]


if __name__ == "__main__":
    for stage, jobs in STAGES.items():
        hours = sum(j.est_hours for j in jobs)
        print(f"stage {stage}: {len(jobs)} jobs, {hours:.1f} GPU-hours")
        for j in jobs:
            print(f"   {j.name:32s} {j.dataset:6s} {j.variant:20s} seed {j.seed:<5d} epochs {j.epochs} "
                  f"~{j.est_hours:.2f} h | score {','.join(j.variants_to_score)}")
