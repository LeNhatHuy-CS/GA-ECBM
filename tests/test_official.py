"""The patch of the official code and the runtime shims."""
import json
import os
import runpy
import sys

import pytest

from helpers import seed


def test_patched_files_compile(official):
    """Every edit applies once and the patched files compile; REPRO_PATCH.diff records them."""
    import py_compile
    for name in ("main.py", "data/data_util.py", "data/celeba.py", "data/cub.py"):
        py_compile.compile(str(official.repo / name), doraise=True)
    json.loads((official.repo / "configs/celeba_inference.json").read_text())
    text = (official.repo / "main.py").read_text()
    assert text.count("# [repro]") == 8, text.count("# [repro]")
    assert "from ga_ecbm.litmodels import build_litmodel as LitModel" in text
    assert (official.repo / "REPRO_PATCH.diff").read_text().strip()


def test_main_reads_job_config(official):
    """The per-job JSON overrides configs/<dataset>.json; CUDA_VISIBLE_DEVICES is only a default."""
    job_file = official.work / "job.json"
    job_file.write_text(json.dumps({"random_seed": 123, "epochs": 7, "repro_variant": "ga_unit_gate", "save_top_k": 1}))
    saved = dict(os.environ), list(sys.argv), os.getcwd()
    try:
        os.environ.update(ECBM_JOB_CONFIG=str(job_file), CUDA_VISIBLE_DEVICES="3")
        sys.argv = ["main.py", "--dataset", "cub", "--random_seed", "5"]
        os.chdir(official.repo)
        namespace = runpy.run_path("main.py", run_name="repro_test")      # parsing only: the __main__ block is skipped
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    finally:
        os.environ.clear()
        os.environ.update(saved[0])
        sys.argv = saved[1]
        os.chdir(saved[2])
    args = namespace["args"]
    assert (args.random_seed, args.epochs, args.repro_variant, args.save_top_k) == (123, 7, "ga_unit_gate", 1)
    assert args.lambda_xy == 3 and args.batch_size == 64 and args.dataset == "cub"     # rest from configs/cub.json
    assert visible == "3", visible                                    # setdefault: the job's GPU is kept


def test_label_loss_shim_equals_official(official):
    """Shim 4: the label loss with the label as index gives the official values and gradients, bit for bit."""
    import torch
    import loss
    assert loss.EBMLoss_label.forward._repro_direct_index
    original = loss.EBMLoss_label.forward._official
    for bs, n, dtype in ((512, 256, torch.int64), (64, 200, torch.int64), (7, 5, torch.float32), (1, 3, torch.int32)):
        criterion = loss.EBMLoss_label(list(range(n)), device="cpu")
        seed(bs + n)
        energy = torch.randn(bs, n, dtype=torch.float64 if bs == 7 else torch.float32)
        gt = torch.randint(0, n, (bs,)).to(dtype)
        values, grads = [], []
        for forward in (original, loss.EBMLoss_label.forward):
            e = energy.clone().requires_grad_(True)
            value = forward(criterion, e, gt)
            value.backward()
            values.append(value.detach())
            grads.append(e.grad)
        assert torch.equal(values[0], values[1]) and torch.equal(grads[0], grads[1]), (bs, n, dtype)
    criterion = loss.EBMLoss_label(list(range(4)), device="cpu")              # a label outside class_list: as official
    for bad in (torch.tensor([0, 4]), torch.tensor([0.5, 1.0])):
        with pytest.raises(ValueError):
            criterion(torch.randn(2, 4), bad)
    shuffled = loss.EBMLoss_label([2, 0, 1], device="cpu")                     # not range(n): the official lookup
    energy, gt = torch.randn(3, 3), torch.tensor([0, 1, 2])
    assert torch.equal(shuffled(energy, gt), original(shuffled, energy, gt))


def test_deterministic_mode_is_warn_only(official):
    import torch
    torch.use_deterministic_algorithms(True)
    assert torch.are_deterministic_algorithms_enabled() and torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    assert not torch.are_deterministic_algorithms_enabled()
