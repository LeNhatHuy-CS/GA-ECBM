"""Scoring: protocol, ECBM inference against the Kaggle notebook, metrics, end-to-end on a fake CelebA folder."""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from helpers import EMB, HID, make_args, seed

REPO_ROOT = Path(__file__).resolve().parents[1]


def notebook_run_optim(n_concepts, n_classes):
    """author_run_optim as written in the Kaggle score notebook of seed 42."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    notebook = REPO_ROOT / "kaggle/notebooks/seed42/ga_ecbm_cub_score_kaggle.ipynb"
    for cell in json.loads(notebook.read_text())["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "author_run_optim":
                from utils import EarlyStopping
                namespace = {"torch": torch, "nn": nn, "F": F, "EarlyStopping": EarlyStopping,
                             "N_CONCEPTS": n_concepts, "N_CLASSES": n_classes, "DEVICE": torch.device("cpu")}
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(notebook), "exec"), namespace)
                return namespace["author_run_optim"]
    raise AssertionError("author_run_optim not found in the score notebook")


def test_scoring_protocol(official):
    """Plans (47 CUB subsets, 64 CelebA); the ECBM inference equals the Kaggle notebook's; evaluate() for both
    models; the inference-only ECBM variants reuse round 1; progress lines."""
    import torch
    from networks.EBM import ECBM
    from ga_ecbm.model import GAECBM
    from ga_ecbm.scoring.ecbm_inference import ROUND1, ROUND2, ecbm_predictor, official_run_optim
    from ga_ecbm.scoring.evaluate import evaluate
    from ga_ecbm.scoring.ga_inference import GA_DECODERS, ga_predictor
    from ga_ecbm.scoring.protocol import intervention_plan
    cub_plan, cel_plan = intervention_plan("cub", 28), intervention_plan("celeba", 6)
    assert len(cub_plan) == 47 and cub_plan[0] == (0.0, []) and cub_plan[-1] == (1.0, list(range(28)))
    assert len(cel_plan) == 64 and len({tuple(g) for _, g in cel_plan}) == 64
    args = make_args("celeba")
    seed(10)
    ecbm = ECBM(args, EMB, 6, HID, 16).eval()
    head = ecbm.energy_model
    features = torch.randn(12, EMB)
    reference = notebook_run_optim(6, 16)
    for lambdas, logits in ((ROUND1, None), (ROUND2["official"], torch.randn(12, 6, 2))):
        mine = official_run_optim(head, features, lambdas, logits)
        theirs = reference(head, features, lambdas, logits)
        assert all(torch.equal(a, b) for a, b in zip(mine[:3], theirs[:3])) and mine[3] == theirs[3]
    labels, concepts = torch.randint(0, 16, (12,)), torch.randint(0, 2, (12, 6))
    group_of = torch.arange(6)
    first_round = []
    for name in ("official", "keep_image"):
        predict = ecbm_predictor(head, features, concepts, "cpu", 8, ROUND2[name], first_round)
        result, cases = evaluate(predict, cel_plan, group_of, labels, concepts)
        assert len(first_round) == 2                                   # two chunks of 8 and 4, run once
        assert len(result["curve"]) == 7 and 0 <= result["intervention_auc"] <= 1
        assert cases["pred_y"].shape == (64, 12) and cases["pred_c"].shape == (64, 12, 1)
    seed(11)
    ga = GAECBM(args, EMB, 6, HID, 16).eval()
    energies = (torch.randn(12, 16), torch.randn(12, 6, 2))
    for decode, use_gate in GA_DECODERS.values():
        lines = []
        result, _ = evaluate(ga_predictor(ga, energies, concepts, "cpu", decode, use_gate), cel_plan,
                             group_of, labels, concepts, progress=lines.append, every=0.0)
        all_verified = result["curve"][-1]
        assert all_verified["concept_accuracy"] == 1.0 and all_verified["subsets"] == 1
        assert all_verified["concept_f1_macro"] == 1.0 and 0 <= result["unintervened"]["class_f1_macro"] <= 1
        # progress: one line before each subset after the first, counting the finished ones
        assert len(lines) == 63 and lines[0].startswith("1/64 subsets done") and lines[-1].startswith("63/64 "), lines[:2]
        assert "min left" in lines[0]


def test_noisy_answers():
    """The wrong answers: none at rate 0; the realised rate; each wrong pair differs from the annotation and copies
    another case's values of the group; nested over the rates; deterministic; CelebA groups are flipped."""
    import torch
    from ga_ecbm.scoring.protocol import noisy_answers
    rng = np.random.default_rng(0)
    groups, start = [], 0
    for _ in range(28):                                                # CUB-like: 28 groups of 1-6 concepts
        size = int(rng.integers(1, 7))
        groups.append(list(range(start, start + size)))
        start += size
    per_class = rng.integers(0, 2, (200, start))                       # class-level annotations, as on CUB
    concepts = torch.as_tensor(per_class[rng.integers(0, 200, 3000)])
    values, wrong = noisy_answers(concepts, groups, 0.0)
    assert torch.equal(values, concepts) and not wrong.any()
    low, high = noisy_answers(concepts, groups, 0.1), noisy_answers(concepts, groups, 0.2)
    assert abs(low[1].float().mean() - 0.1) < 0.01 and abs(high[1].float().mean() - 0.2) < 0.01
    assert (low[1] <= high[1]).all() and low[1].sum() < high[1].sum()
    assert all(torch.equal(a, b) for a, b in zip(low, noisy_answers(concepts, groups, 0.1)))
    for g, index in enumerate(groups):
        answer, truth = low[0][:, index], concepts[:, index]
        assert torch.equal((answer != truth).any(1), low[1][:, g]), g     # wrong exactly where drawn
        kept = low[1][:, g]
        assert torch.equal(high[0][kept][:, index], answer[kept])          # same wrong answer at the larger rate
        patterns = {tuple(row) for row in truth.tolist()}
        assert all(tuple(row) in patterns for row in answer[kept].tolist())   # another case's values of the group
    flags = torch.as_tensor(rng.integers(0, 2, (500, 6)))
    values, wrong = noisy_answers(flags, [[k] for k in range(6)], 0.3)
    assert torch.equal(values, torch.where(wrong, 1 - flags, flags))
    constant = torch.zeros(5, 2, dtype=torch.long)                     # nothing else to answer: never wrong
    assert not noisy_answers(constant, [[0], [1]], 0.9)[1].any()


def test_macro_f1_matches_sklearn_and_cases_file(tmp_path):
    from sklearn.metrics import f1_score
    from ga_ecbm.scoring import metrics
    rng = np.random.default_rng(0)
    labels, pred = rng.integers(0, 20, 300), rng.integers(0, 25, 300)      # some predicted classes are never true
    expected = f1_score(labels, pred, labels=np.unique(labels), average="macro", zero_division=0)
    assert abs(metrics.class_f1_macro(labels, pred) - expected) < 1e-12
    concepts, pred_c = rng.integers(0, 2, (300, 6)), rng.integers(0, 2, (300, 6))
    expected = np.mean([f1_score(concepts[:, j], pred_c[:, j], average="macro") for j in range(6)])
    assert abs(metrics.concept_f1_macro(concepts, pred_c) - expected) < 1e-12
    path = tmp_path / "cases_val_fake.npz"                              # layout written by the scoring
    np.savez_compressed(path, labels=labels.astype(np.int16), concepts=np.packbits(concepts.astype(np.uint8), axis=1),
                        n_concepts=6, ratios=np.array([0.0, 1.0]), pred_y=np.stack([pred, labels]).astype(np.int16),
                        pred_c=np.stack([np.packbits(pred_c.astype(np.uint8), axis=1)] * 2))
    assert metrics.from_cases(path) == (metrics.class_f1_macro(labels, pred), metrics.concept_f1_macro(concepts, pred_c))


def run_module(*args):
    return subprocess.run([sys.executable, "-m", *args], capture_output=True, text=True, cwd=REPO_ROOT)


def test_score_end_to_end_on_fake_celeba(official, celeba):
    """Scoring on the fake CelebA folder with untrained weights saved as a Lightning checkpoint; then the saved
    energies, the qualitative split, collect, status, --separate and the speed benchmark."""
    import torch
    from networks.EBM import ECBM
    from ga_ecbm.analysis import qualitative
    from ga_ecbm.model import GAECBM
    from ga_ecbm.pipeline import bench_speed, jobs
    from ga_ecbm.scoring import score
    from ga_ecbm.scoring.loading import model_args
    work = official.work
    reports = {}
    for name in ("smoke_cel_ga", "smoke_cel_ecbm"):
        job = jobs.get(name)
        args = model_args(official.repo, job)
        seed(12)
        model = (GAECBM if job.kind == "ga" else ECBM)(args, args.emb_size, args.cpt_size, args.hid_size, args.n_classes)
        exp = work / "runs" / name / "exp"
        exp.mkdir(parents=True)
        torch.save({"state_dict": {f"network.{k}": v for k, v in model.state_dict().items()}, "epoch": 1},
                   exp / "last.ckpt")
        reports[name] = score.score(job, work, limit=job.score_limit, log=lambda message: None)
        assert score.scored(job, work)
        assert set(reports[name]["variants"]) == set(job.variants_to_score)
        assert reports[name]["n_cases"] == 5 and reports[name]["checkpoint_epochs"] == 2
        for variant in job.variants_to_score:
            cases = np.load(work / "runs" / name / f"cases_val_{variant}.npz")
            assert cases["pred_y"].shape == (64, 5) and cases["pred_c"].shape == (64, 5, 1)
    assert reports["smoke_cel_ecbm"]["inference_chunk"] == 512 and len(reports["smoke_cel_ga"]["gate"]) == 7

    # energies_<split>.npz (GA only): the posterior recomputed from the saved arrays gives the scored predictions
    assert not (work / "runs" / "smoke_cel_ecbm" / "energies_val.npz").exists()
    saved = np.load(work / "runs" / "smoke_cel_ga" / "energies_val.npz")
    cases = np.load(work / "runs" / "smoke_cel_ga" / "cases_val_posterior.npz")
    n = int(saved["n_concepts"])
    values = np.unpackbits(saved["concepts"], axis=1)[:, :n]
    groups, plan = json.loads(str(saved["groups"])), json.loads(str(cases["subsets"]))
    t1 = -saved["e_concept"][..., 1][:, None, :].astype(np.float64) + saved["theta"][None]
    t0 = np.broadcast_to(-saved["e_concept"][..., 0][:, None, :].astype(np.float64), t1.shape)
    labels = saved["labels"].astype(int)
    for j, verified in enumerate(plan):
        per_concept = np.logaddexp(t0, t1)
        index = [i for g in verified for i in groups[g]]
        if index:
            observed = np.where(values[:, None, :] == 1, t1, t0)
            per_concept[..., index] = observed[..., index]
        logit = -saved["gate"][len(verified)] * saved["e_class"] + saved["label_bias"][None] + per_concept.sum(-1)
        p = np.exp(logit - logit.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        assert (p.argmax(1) == cases["pred_y"][j]).all(), j
        assert np.abs(p[np.arange(len(labels)), labels] - cases["p_true"][j].astype(np.float64)).max() < 2e-3, j

    # noise: a separate file per rate and variant; the GA posterior uses the wrong answers (recomputed from the saved
    # energies with the noisy values), the metrics the annotations; the files without noise stay as they were
    from ga_ecbm.scoring.protocol import noisy_answers
    before = {path.name: path.read_bytes() for path in (work / "runs" / "smoke_cel_ga").glob("*") if path.is_file()}
    noisy = score.score(jobs.get("smoke_cel_ga"), work, variants=["posterior"], limit=5, log=lambda message: None,
                        separate=True, noise=0.5)
    after = {path.name: path.read_bytes() for path in (work / "runs" / "smoke_cel_ga").glob("*") if path.is_file()}
    assert {name: data for name, data in after.items() if name in before} == before
    assert sorted(set(after) - set(before)) == ["cases_val_noise50_posterior.npz", "score_val_noise50_posterior.json"]
    assert noisy["noise"]["rate"] == 0.5 and 0 < noisy["noise"]["wrong_fraction"] < 1
    assert score.scored_variant(jobs.get("smoke_cel_ga"), work, "val", "posterior", 0.5) is False   # limited
    noisy_cases = np.load(work / "runs" / "smoke_cel_ga" / "cases_val_noise50_posterior.npz")
    answers, wrong = noisy_answers(torch.as_tensor(values), groups, 0.5)
    assert (np.unpackbits(noisy_cases["noise_wrong"], axis=1)[:, :len(groups)] == wrong.numpy()).all()
    answers = answers.numpy()
    for j, verified in enumerate(plan):
        per_concept = np.logaddexp(t0, t1)
        index = [i for g in verified for i in groups[g]]
        if index:
            observed = np.where(answers[:, None, :] == 1, t1, t0)
            per_concept[..., index] = observed[..., index]
        logit = -saved["gate"][len(verified)] * saved["e_class"] + saved["label_bias"][None] + per_concept.sum(-1)
        assert (logit.argmax(1) == noisy_cases["pred_y"][j]).all(), j
    noisy_ecbm = score.score(jobs.get("smoke_cel_ecbm"), work, variants=["official"], limit=5,
                             log=lambda message: None, separate=True, noise=0.5)
    assert noisy_ecbm["variants"]["official"]["unintervened"] == \
        reports["smoke_cel_ecbm"]["variants"]["official"]["unintervened"]            # round 1 needs no answer
    assert (work / "runs" / "smoke_cel_ecbm" / "cases_val_noise50_official.npz").exists()

    # qualitative: same posterior per case; the log-odds split (image + b_y + groups) adds up to the logit gap
    scores = qualitative.GAScores(work / "runs" / "smoke_cel_ga" / "energies_val.npz")
    ga_cases = qualitative.load_cases(work / "runs" / "smoke_cel_ga" / "cases_val_posterior.npz")
    assert ga_cases["subsets"] == [tuple(g) for g in plan] and (ga_cases["labels"] == labels).all()
    classes, names, _, _ = qualitative.generic_names(scores.e_class.shape[1], n)
    for j, verified in enumerate(ga_cases["subsets"]):
        for i in range(len(labels)):
            p = scores.probabilities(i, verified)
            assert int(p.argmax()) == ga_cases["pred_y"][j, i] and abs(p[labels[i]] - ga_cases["p_true"][j, i]) < 2e-3
            text, a, b, image, bias, terms = qualitative.explain(scores, i, verified, classes, names)
            assert a == p.argmax() and abs(image + bias + terms.sum() - np.log(p[a] / p[b])) < 1e-8, (i, j)
    last = qualitative.explain(scores, 0, ga_cases["subsets"][-1], classes, names)
    assert "(verified," in last[0] or all(abs(t) <= 0.05 for t in last[5])
    # the guard is checked with the flag unset: start.sh runs these tests with ALLOW_TEST_SCORING=1 on a test stage
    saved_flag = os.environ.pop("ALLOW_TEST_SCORING", None)
    try:
        with pytest.raises(SystemExit):
            score.score(jobs.get("smoke_cel_ga"), work, splits=("test",), log=lambda message: None)
    finally:
        if saved_flag is not None:
            os.environ["ALLOW_TEST_SCORING"] = saved_flag
    pulled = work / "pulled"                                           # as after scripts/vast/pull.sh, without the limit
    for name, job_name, variant in (("smoke_cel_ga", "cel_ga_s42", "ga"), ("smoke_cel_ecbm", "cel_ecbm_s42", "ecbm")):
        report = dict(reports[name], job=job_name, variant=variant, seed=42, limit=None)
        (pulled / job_name).mkdir(parents=True)
        (pulled / job_name / "score_val.json").write_text(json.dumps(report))
    out = run_module("ga_ecbm.analysis.collect", "--runs", str(pulled))
    assert out.returncode == 0 and "Reproduction gate" in out.stdout and "paired by seed" in out.stdout, out.stderr
    out = run_module("ga_ecbm.pipeline.status", "--work", str(work))
    assert out.returncode == 0 and "smoke_cel_ga" in out.stdout, out.stderr

    # --separate (score_stage): one file per variant, same numbers as the merged file
    ecbm_job = jobs.get("smoke_cel_ecbm")
    single = score.score(ecbm_job, work, variants=["keep_image"], limit=ecbm_job.score_limit,
                         log=lambda message: None, separate=True)
    separate_file = work / "runs" / "smoke_cel_ecbm" / "score_val_keep_image.json"
    assert separate_file.exists() and list(json.loads(separate_file.read_text())["variants"]) == ["keep_image"]
    assert single["variants"]["keep_image"]["intervention_auc"] == \
        reports["smoke_cel_ecbm"]["variants"]["keep_image"]["intervention_auc"]
    assert not score.scored_variant(ecbm_job, work, "val", "keep_image")      # limited scoring does not count

    # collect: per-variant files are read, and the ablation section compares ECBM clean targets / ablations
    staged = work / "staged"
    base = reports["smoke_cel_ecbm"]["variants"]["official"]
    for job_name, variant, scoring, shift in (("cub_ecbm_s42", "ecbm", "official", 0.0),
                                              ("cub_ecbm_clean_targets_s42", "ecbm_clean_targets", "official", 0.015),
                                              ("cub_ga_s42", "ga", "posterior", 0.05),
                                              ("cub_ga_unit_gate_s42", "ga_unit_gate", "posterior", 0.025),
                                              ("cub_ga_base_only_s42", "ga_base_only", "posterior", 0.01)):
        result = json.loads(json.dumps(base))
        result["intervention_auc"] = base["intervention_auc"] + shift
        (staged / job_name).mkdir(parents=True)
        (staged / job_name / f"score_val_{scoring}.json").write_text(json.dumps(
            {"job": job_name, "dataset": "cub", "variant": variant, "seed": 42, "checkpoint_epochs": 300,
             "limit": None, "variants": {scoring: result}}))
    out = run_module("ga_ecbm.analysis.collect", "--runs", str(staged))
    assert out.returncode == 0, out.stderr
    assert "-> BETTER (int_auc)" in out.stdout, out.stdout                     # +0.015 >= 0.01
    assert "c. gate" in out.stdout and "(close to the threshold" in out.stdout, out.stdout   # +0.025
    assert "c. structure" in out.stdout and "c. added losses" in out.stdout, out.stdout

    # bench_speed on the fake folder (CPU): one row per k, ECBM reports its optimisation steps
    for name in ("smoke_cel_ga", "smoke_cel_ecbm"):
        timing = bench_speed.bench(jobs.get(name), work, cases=5, log=lambda message: None)
        assert [row["k"] for row in timing["per_k"]] == list(range(7)) and timing["backbone_ms_per_image"] > 0
        assert ("steps_mean" in timing["per_k"][1]) == (name == "smoke_cel_ecbm")
        assert (work / "runs" / name / "bench_speed.json").exists()
