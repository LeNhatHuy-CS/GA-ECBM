"""CBM / CEM baselines (results/baselines/PLAN.md): model, training step, intervention, scoring and the extra stages."""
import json

import numpy as np

from helpers import batch, make_args, recorder, seed


def test_variants_follow_the_cem_celeba_configuration():
    """Settings taken from the CelebA configuration of the official CEM code (ga_ecbm.baselines)."""
    from ga_ecbm.variants import expand
    cbm, cem = expand("cbm"), expand("cem")
    assert (cbm["kind"], cbm["arch"], cbm["concept_loss_weight"], cbm["train_intervention_prob"]) == ("cbm", "cbm", 10, 0)
    assert (cem["kind"], cem["arch"], cem["cem_emb"], cem["concept_loss_weight"], cem["train_intervention_prob"]) == (
        "cbm", "cem", 32, 10, 0.25)


def test_baseline_litmodel_trains_and_validates(official):
    """BaselineLitModel: official optimizer and scheduler key, finite loss, the logged keys, on the CelebA layout."""
    import torch
    from ga_ecbm.baselines import ConceptBaseline
    from ga_ecbm.litmodels import BaselineLitModel, build_litmodel
    for variant in ("cbm", "cem"):
        args = make_args("celeba", repro_variant=variant)
        model = build_litmodel(str(official.work), args)
        assert type(model) is BaselineLitModel and isinstance(model.network, ConceptBaseline)
        assert model.network.arch == variant
        optim = model.configure_optimizers()
        assert type(optim["optimizer"]) is torch.optim.SGD and optim["monitor"] == "epoch_loss_epoch"
        logged = recorder(model)
        seed(3)
        loss = model.training_step(batch(args, celeba_layout=True), 0)
        assert torch.isfinite(loss) and loss.requires_grad
        assert {"epoch_loss", "epoch_loss_task", "epoch_loss_concept", "accuracy_train_y"} <= set(logged)
        assert abs(logged["epoch_loss"] - (logged["epoch_loss_task"] + 10 * logged["epoch_loss_concept"])) < 1e-4
        model.validation_step(batch(args, celeba_layout=True), 0)
        assert "epoch_val_loss" in logged and "accuracy_val_c_overall" in logged
        loss.backward()
        assert model.network.backbone.fc.weight.grad is not None          # the backbone is trained end to end


def test_cem_randint_and_intervention(official, monkeypatch):
    """RandInt only in training, one draw per concept shared by the batch, concept loss before the intervention;
    the scoring intervention sets the verified probabilities and leaves the others; CBM has no RandInt."""
    import torch
    from helpers import EMB
    from ga_ecbm.baselines import ConceptBaseline
    seed(4)
    model = ConceptBaseline("cem", 6, 16, emb_size=EMB, train_intervention_prob=1.0).eval()
    images, (labels, concepts) = batch(make_args("celeba"), celeba_layout=True)
    heads = model.heads(images)
    assert heads[0].shape == (10, 6) and heads[1].shape == (10, 6, 64)
    every = torch.ones_like(heads[0], dtype=torch.bool)
    _, _, logits, probs = model.losses(images, labels, concepts, train=True)      # p = 1: every concept replaced
    expected = model.label_logits(concepts.float(), heads[1])
    assert torch.allclose(logits, expected, atol=1e-6)
    assert torch.allclose(probs, heads[0])                                 # the concept loss sees the predictions
    _, _, logits_eval, _ = model.losses(images, labels, concepts, train=False)
    assert torch.allclose(logits_eval, model.label_logits(heads[0], heads[1]), atol=1e-6)
    p_y, p_c = model.predict(heads, every, concepts.long())
    assert torch.equal(p_c, concepts.float()) and torch.allclose(p_y, expected.softmax(-1), atol=1e-6)
    mask = torch.zeros_like(every)
    mask[:, 2] = True
    _, p_c = model.predict(heads, mask, concepts.long())
    rest = [0, 1, 3, 4, 5]
    assert torch.equal(p_c[:, 2], concepts[:, 2].float()) and torch.equal(p_c[:, rest], heads[0][:, rest])

    # one Bernoulli draw per concept, shared by every case of the batch: with concept 2 drawn, the logits equal those
    # with concept 2 replaced in every row
    shapes = []
    monkeypatch.setattr(torch, "bernoulli", lambda p: shapes.append(tuple(p.shape)) or (torch.arange(6) == 2).float())
    model.train_intervention_prob = 0.25
    _, _, logits, _ = model.losses(images, labels, concepts, train=True)
    assert shapes == [(6,)]
    replaced = heads[0].clone()
    replaced[:, 2] = concepts[:, 2]
    assert torch.allclose(logits, model.label_logits(replaced, heads[1]), atol=1e-6)
    model.losses(images, labels, concepts, train=False)
    assert shapes == [(6,)]                                                # no draw outside training

    cbm = ConceptBaseline("cbm", 6, 16, emb_size=EMB)
    assert cbm.train_intervention_prob == 0 and len(cbm.heads(images)) == 1
    cbm.losses(images, labels, concepts, train=True)
    assert shapes == [(6,)]
    p_y, _ = cbm.predict(cbm.heads(images), every, concepts.long())        # all verified: the label sees only c
    assert torch.allclose(p_y, cbm.c2y(concepts.float()).softmax(-1), atol=1e-6)


def test_score_baselines_on_fake_celeba(official, celeba):
    """Scoring of CBM / CEM checkpoints on the fake CelebA folder: cases files, verified concepts at their answers,
    the label of every subset recomputed from the saved concepts (CBM), and noise in separate files."""
    import torch
    from ga_ecbm.baselines import ConceptBaseline
    from ga_ecbm.pipeline import jobs
    from ga_ecbm.scoring import score
    from ga_ecbm.scoring.loading import model_args
    from ga_ecbm.variants import expand
    work = official.work
    for name in ("smoke_cel_cbm", "smoke_cel_cem"):
        job = jobs.get(name)
        args = model_args(official.repo, job)
        seed(13)
        model = ConceptBaseline.from_spec(args, expand(job.variant))
        exp = work / "runs" / name / "exp"
        exp.mkdir(parents=True)
        torch.save({"state_dict": {f"network.{k}": v for k, v in model.state_dict().items()}, "epoch": 0},
                   exp / "last.ckpt")
        report = score.score(job, work, limit=job.score_limit, log=lambda message: None)
        assert score.scored(job, work) and set(report["variants"]) == {"replace"} and report["arch"] == job.variant
        result = report["variants"]["replace"]
        assert len(result["subsets"]) == 64 and result["subsets"][0]["harm_rate"] == 0.0
        full = result["subsets"][-1]
        assert full["concept_accuracy"] == 1.0 and full["overall_concept_accuracy"] == 1.0
        cases = np.load(work / "runs" / name / "cases_val_replace.npz")
        n = int(cases["n_concepts"])
        truth = np.unpackbits(cases["concepts"], axis=1)[:, :n]
        plan = json.loads(str(cases["subsets"]))
        base = np.unpackbits(cases["pred_c"][0], axis=1)[:, :n]
        for j, verified in enumerate(plan):
            pred_c = np.unpackbits(cases["pred_c"][j], axis=1)[:, :n]
            assert (pred_c[:, verified] == truth[:, verified]).all(), j
            others = [k for k in range(n) if k not in verified]
            assert (pred_c[:, others] == base[:, others]).all(), j          # no propagation to unverified concepts
        noisy = score.score(job, work, variants=["replace"], limit=5, log=lambda message: None, separate=True, noise=0.5)
        assert noisy["noise"]["rate"] == 0.5
        assert (work / "runs" / name / "score_val_noise50_replace.json").exists()


def test_extra_stages():
    """extra_val / extra_test: baselines at 0, 0.1, 0.2 and ECBM (keep-image) at 0.1, 0.2 only, so the existing
    keep-image scores without wrong answers are never written again; stage 4 trains the six baseline runs."""
    from ga_ecbm.pipeline import jobs
    assert sorted(j.name for j in jobs.STAGES["4"]) == sorted(
        f"cel_{v}_s{s}" for v in ("cbm", "cem") for s in jobs.SEEDS)
    assert all(j.kind == "cbm" and j.dataset == "celeba" for j in jobs.STAGES["4"] + jobs.STAGES["4s"])
    for stage, split in (("extra_val", "val"), ("extra_test", "test")):
        tasks = jobs.score_tasks(stage)
        assert len(tasks) == 6 * 3 + 3 * 2 and len({t.name for t in tasks}) == len(tasks)
        keep = [t for t in tasks if t.job.kind == "ecbm"]
        assert {t.variants for t in keep} == {("keep_image",)} and {t.noise for t in keep} == {0.1, 0.2}
        base = [t for t in tasks if t.job.kind == "cbm"]
        assert {t.variants for t in base} == {("replace",)} and {t.noise for t in base} == {0.0, 0.1, 0.2}
        outputs = jobs.score_outputs(stage)
        assert f"score_{split}_keep_image.json" not in outputs["cel_ecbm_s42"]
        assert f"score_{split}_noise20_keep_image.json" in outputs["cel_ecbm_s42"]
        assert jobs.STAGE_GPUS[stage] == 2
    assert len(jobs.score_tasks("noise_test")) == 24                       # stages without parts are unchanged


def test_baseline_tables_verdicts(tmp_path):
    """baseline_tables on made-up score files: loading from the three folders, the verdicts and the published check."""
    from ga_ecbm.analysis import baseline_tables as bt
    from ga_ecbm.pipeline.jobs import SEEDS

    def write(folder, job, split, variant, rate, auc, harm, class_acc=0.3):
        curve = [{"ratio": r, "class_accuracy": auc, "harm_rate": 0.0 if r == 0 else harm, "help_rate": 0.02}
                 for r in (0.0, 0.5, 1.0)]
        result = {"intervention_auc": auc, "curve": curve,
                  "unintervened": {"class_accuracy": class_acc, "concept_accuracy": 0.86, "concept_f1_macro": 0.85,
                                   "overall_concept_accuracy": 0.45}}
        tag = f"{split}_noise{round(rate * 100):02d}" if rate else split
        path = tmp_path / folder / job / f"score_{tag}_{variant}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"limit": None, "variants": {variant: result}}))

    for i, seed in enumerate(SEEDS):
        for rate in bt.RATES:
            write("runs" if rate == 0 else "noisy", f"cel_ga_s{seed}", "test", "posterior", rate, 0.40 - rate / 10, 0.002)
            write("baselines" if rate else "runs", f"cel_ecbm_s{seed}", "test", "keep_image", rate,
                  0.40 - rate / 5 + i * 0.001, 0.07)
            write("baselines", f"cel_cbm_s{seed}", "test", "replace", rate, 0.30, 0.05, class_acc=0.25)
            write("baselines", f"cel_cem_s{seed}", "test", "replace", rate, 0.39 + 0.001 * i, 0.06, class_acc=0.29)
    folders = [tmp_path / "runs", tmp_path / "noisy", tmp_path / "baselines"]
    table, curves = bt.collect(folders, "test")
    assert set(table) == {"ga", "keep_image", "cbm", "cem"} and set(table["cbm"]) == set(bt.RATES)
    verdict = bt.verdicts(table)
    assert verdict["cbm@0.0"]["verdict"] == "BETTER"                     # +0.10 AUC, 4.8 points less harm
    assert verdict["cem@0.0"]["verdict"] == "PARTLY" and not verdict["cem@0.0"]["auc_criterion"]
    assert "keep_image@0.0" not in verdict and verdict["keep_image@0.2"]["verdict"] in ("KEPT", "PARTLY")
    assert verdict["keep_image@0.2"]["degradation"] == "GA-ECBM degrades less"
    repro = bt.reproduction(table)
    assert repro["cbm"]["class_accuracy"]["comparable"] and not repro["cem"]["class_accuracy"]["comparable"]
    text = bt.markdown(table, curves, verdict, repro, "test")
    assert "**BETTER**" in text and "CEM" in text
