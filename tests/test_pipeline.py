"""Job list, GPU plans, scoring-stage bookkeeping, the output check after a pull and the budget check."""
import contextlib
import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_jobs_config_and_plan(tmp_path):
    from ga_ecbm.pipeline import jobs, run_job, run_stage, score_stage
    names = [j.name for stage in jobs.STAGES.values() for j in stage]
    assert len(names) == len(set(names))
    assert not any(j.dataset == "celeba" and j.variant == "ecbm_clean_targets" for j in jobs.ALL.values())
    job = jobs.get("cub_ga_s123")
    config = run_job.job_config(job, 300, tmp_path / "nothing")
    assert (config["random_seed"], config["epochs"], config["repro_variant"], config["resume_from_checkpoint"]) == (
        123, 300, "ga", None)
    plan, makespan = run_stage.lpt_plan(jobs.STAGES["2"], 4)
    assert len(plan) == 8 and makespan < sum(j.est_hours for j in jobs.STAGES["2"])
    # stage 3a on 2 GPUs: ECBM clean targets alone on one GPU, the 8 CelebA jobs on the other, about 7.1 h
    plan, makespan = run_stage.lpt_plan(jobs.STAGES["3a"], jobs.STAGE_GPUS["3a"])
    assert len(plan) == 9 and makespan < 7.2, makespan
    assert {gpu for job, gpu, _, _ in plan if job.dataset == "celeba"} == {1}
    assert {(j.dataset, j.variant) for j in jobs.STAGES["3b"]} == {("cub", "ecbm"), ("cub", "ga_unit_gate"),
                                                                   ("cub", "ga_base_only")}
    # stage 3c: the two CUB ablations at seeds 123 / 2026, one job per GPU on the default 4 GPUs, about 4.9 h
    assert sorted(j.name for j in jobs.STAGES["3c"]) == ["cub_ga_base_only_s123", "cub_ga_base_only_s2026",
                                                         "cub_ga_unit_gate_s123", "cub_ga_unit_gate_s2026"]
    assert "3c" not in jobs.STAGE_GPUS and set(jobs.STAGES["3c"]) <= {jobs.get(n) for n in jobs.TRAINED}
    plan, makespan = run_stage.lpt_plan(jobs.STAGES["3c"], 4)
    assert len({gpu for _, gpu, _, _ in plan}) == 4 and makespan < 5.0, makespan
    assert jobs.get("smoke_cub_ga").epochs == (2, 3)
    # scoring stage "test": ECBM one task per variant, GA one task for all its variants, the bench jobs timed
    tasks = jobs.score_tasks("test")
    ecbm_tasks = [t for t in tasks if t.job.kind == "ecbm" and t.variants != ("bench",)]
    assert all(len(t.variants) == 1 for t in ecbm_tasks)
    assert {t.job.name for t in tasks if t.variants == ("bench",)} == set(jobs.SCORE_STAGES["test"]["bench"])
    assert {t.job.name for t in tasks if t.variants != ("bench",)} == set(jobs.TRAINED)
    assert jobs.SCORE_STAGES["test"]["split"] == "test" and jobs.STAGE_GPUS["test"] == 2
    plan, makespan = score_stage.lpt_slots(tasks, 4)
    assert len(plan) == len(tasks) and makespan >= max(t.hours for t in tasks)
    command = score_stage.command(ecbm_tasks[0], Path("/w"), "test")
    assert "--separate" in command and command[command.index("--splits") + 1] == "test"


def budget_module():
    spec = importlib.util.spec_from_file_location("vast_budget", REPO_ROOT / "scripts" / "vast" / "budget.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scoring_stage_bookkeeping(tmp_path, monkeypatch):
    """Vast scoring stage: one console file per task, every output listed and checked after the pull, budget check."""
    from ga_ecbm.pipeline import jobs, score_stage
    tasks = jobs.score_tasks("test")
    names = [score_stage.out_file(Path("/w/runs"), t, "test").name for t in tasks if t.job.name == "cub_ecbm_s42"]
    assert sorted(names) == ["score_test_bench.out", "score_test_keep_image.out", "score_test_official.out"], names
    outputs = jobs.score_outputs("test")
    assert set(outputs) == set(jobs.TRAINED)
    assert outputs["cub_ecbm_s123"] == ["score_test_official.json", "cases_test_official.npz",
                                        "score_test_keep_image.json", "cases_test_keep_image.npz"]
    assert "energies_test.npz" in outputs["cel_ga_unit_gate_s42"] and "bench_speed.json" in outputs["cel_ga_s42"]
    # a complete pull passes; a missing file, a limited scoring or a broken npz is reported as MISSING (exit 1)
    pulled = tmp_path / "pulled"
    for job, files in outputs.items():
        (pulled / job).mkdir(parents=True)
        for name in files:
            if name.endswith(".npz"):
                np.savez_compressed(pulled / job / name, x=np.zeros(1))
            else:
                variant = name[len("score_test_"):-len(".json")]
                (pulled / job / name).write_text(json.dumps({"limit": None, "variants": {variant: {}}}))
    (pulled / "score_test_summary.json").write_text(json.dumps({"a": {"status": "done"}}))

    def check(*extra):
        return subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "vast" / "check_pull.py"), *extra],
                              capture_output=True, text=True)
    out = check("test", str(pulled))
    assert out.returncode == 0 and "MISSING" not in out.stdout, out.stdout + out.stderr
    total = sum(len(files) for files in outputs.values())
    assert f"{total}/{total} output files complete" in out.stdout, out.stdout
    (pulled / "cub_ga_s42" / "energies_test.npz").unlink()
    (pulled / "cub_ecbm_s42" / "score_test_official.json").write_text(json.dumps({"limit": 64, "variants": {"official": {}}}))
    (pulled / "cel_ecbm_s42" / "cases_test_keep_image.npz").write_text("cut off")
    (pulled / "score_test_summary.json").write_text(json.dumps({"cub_ga_s42:posterior+map+gate_off": {"status": "failed"}}))
    out = check("test", str(pulled))
    assert out.returncode == 1 and out.stdout.count("MISSING") == 3, out.stdout
    assert "MISSING cub_ga_s42/energies_test.npz: not there" in out.stdout
    assert "first 64 cases only" in out.stdout and "not a readable npz" in out.stdout
    assert "failed tasks in score_test_summary.json: cub_ga_s42" in out.stdout
    out = check("3b", str(pulled))                                    # training stages: pull.sh checks them
    assert out.returncode == 0 and out.stdout == "", out.stdout
    # budget: the upper estimate (one task per GPU) against the budget and the Vast credit, or with PER_GPU=N the
    # estimate with N tasks per GPU
    budget = budget_module()
    monkeypatch.setattr(budget, "LEDGER", tmp_path / "ledger.json")    # empty ledger, nothing written by check
    upper = budget.makespan("test", 2) + jobs.SETUP_HOURS
    assert budget.makespan("test", 2, per_gpu=2) < budget.makespan("test", 2) <= budget.makespan("test", 1)
    for credit_now, expected in ((None, 0), (upper * 0.456 + 0.01, 0), (upper * 0.456 - 0.01, 1)):
        with contextlib.redirect_stdout(io.StringIO()) as text:
            assert budget.check("test", 0.456, 2, credit_now) == expected, (credit_now, text.getvalue())
    assert "LOW CREDIT" in text.getvalue()
    shared = budget.makespan("test", 2, per_gpu=4) + jobs.SETUP_HOURS
    monkeypatch.setenv("PER_GPU", "4")
    with contextlib.redirect_stdout(io.StringIO()) as text:
        assert budget.check("test", 0.456, 2, shared * 0.456 + 0.01) == 0
    assert "upper estimate" in text.getvalue()
    monkeypatch.delenv("PER_GPU")
    monkeypatch.setenv("ALLOW_LOW_CREDIT", "1")
    with contextlib.redirect_stdout(io.StringIO()):
        assert budget.check("test", 0.456, 2, 1.0) == 0
    assert not (tmp_path / "ledger.json").exists()


def test_noise_stages(tmp_path):
    """Noise stages: one task per (job, rate), ECBM official and GA-ECBM posterior + gate_off of the three seeds; their
    console files, commands and output names carry the rate; no energies; the pull check accepts them."""
    from ga_ecbm.pipeline import jobs, score_stage
    for stage, split in (("noise_val", "val"), ("noise_test", "test")):
        tasks = jobs.score_tasks(stage)
        assert len(tasks) == 24 and len({t.name for t in tasks}) == 24
        assert {t.noise for t in tasks} == {0.1, 0.2} and {t.job.name for t in tasks} == set(jobs.NOISE_JOBS)
        assert {t.variants for t in tasks if t.job.kind == "ecbm"} == {("official",)}
        assert {t.variants for t in tasks if t.job.kind == "ga"} == {("posterior", "gate_off")}
        assert jobs.STAGE_GPUS[stage] == 2 and jobs.SCORE_STAGES[stage]["split"] == split
        names = sorted(score_stage.out_file(Path("/w/runs"), t, stage).name for t in tasks if t.job.name == "cub_ecbm_s42")
        assert names == [f"score_{stage}_official@noise10.out", f"score_{stage}_official@noise20.out"], names
        command = score_stage.command(tasks[0], Path("/w"), split)
        assert command[command.index("--noise") + 1] in ("0.1", "0.2")
    hours = {t.job.name: t.hours for t in jobs.score_tasks("noise_val")}
    assert abs(hours["cub_ecbm_s42"] - 4.7 * 1198 / 5794) < 1e-9
    assert all(score_stage.command(t, Path("/w"), "test").count("--noise") == 0 for t in jobs.score_tasks("test"))
    outputs = jobs.score_outputs("noise_test")
    assert outputs["cub_ga_s42"] == [f"{kind}_test_noise{p}_{v}.{ext}" for p in ("10", "20") for v in ("posterior", "gate_off")
                                     for kind, ext in (("score", "json"), ("cases", "npz"))]
    assert outputs["cel_ecbm_s123"] == ["score_test_noise10_official.json", "cases_test_noise10_official.npz",
                                        "score_test_noise20_official.json", "cases_test_noise20_official.npz"]
    pulled = tmp_path / "pulled"
    for job, files in outputs.items():
        (pulled / job).mkdir(parents=True)
        for name in files:
            if name.endswith(".npz"):
                np.savez_compressed(pulled / job / name, x=np.zeros(1))
            else:
                variant = name.rsplit("_", 1)[1][:-len(".json")]
                (pulled / job / name).write_text(json.dumps({"limit": None, "variants": {variant: {}}}))
    (pulled / "score_noise_test_summary.json").write_text(json.dumps({"a": {"status": "done"}}))
    script = str(REPO_ROOT / "scripts" / "vast" / "check_pull.py")
    out = subprocess.run([sys.executable, script, "noise_test", str(pulled)], capture_output=True, text=True)
    assert out.returncode == 0 and "72/72 output files complete" in out.stdout, out.stdout + out.stderr
    (pulled / "cub_ga_s42" / "score_test_noise20_gate_off.json").write_text(
        json.dumps({"limit": None, "variants": {"posterior": {}}}))
    out = subprocess.run([sys.executable, script, "noise_test", str(pulled)], capture_output=True, text=True)
    assert out.returncode == 1 and "MISSING cub_ga_s42/score_test_noise20_gate_off.json: variant" in out.stdout, out.stdout


def test_jobs_cli_lists_stages():
    out = subprocess.run([sys.executable, "-m", "ga_ecbm.pipeline.jobs"], capture_output=True, text=True, cwd=REPO_ROOT)
    assert out.returncode == 0 and "3c" in out.stdout and "test" in out.stdout, out.stdout + out.stderr
