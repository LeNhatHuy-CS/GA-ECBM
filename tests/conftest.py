"""Shared fixtures of the CPU tests (no training, no download, no GPU).

Most tests need a clone of the official code, xmed-lab/ECBM at commit d38c43a:
  python -m pytest tests --official PATH      or      ECBM_OFFICIAL=PATH python -m pytest
(give the tests folder with --official PATH: otherwise pytest takes PATH for a test path and does not read the
project's configuration). The clone is copied to a temporary folder and patched there; the ResNet-101 backbone
is replaced by a tiny linear layer and Tensor.cuda() by a no-op, so the official model code runs unchanged on small
random inputs. Without a clone those tests are skipped.
"""
import os
import shutil
from argparse import Namespace
from pathlib import Path

import pytest

from helpers import EMB, fake_kaggle_celeba


def pytest_addoption(parser):
    parser.addoption("--official", default=os.environ.get("ECBM_OFFICIAL"),
                     help="clean clone of xmed-lab/ECBM at commit d38c43a")


@pytest.fixture(scope="session")
def official(request, tmp_path_factory):
    """Patched copy of the official code on sys.path, with a tiny backbone: Namespace(work, repo, diff)."""
    source = request.config.getoption("--official")
    if not source:
        pytest.skip("needs --official PATH (clean clone of xmed-lab/ECBM at d38c43a) or ECBM_OFFICIAL")
    from ga_ecbm.official import patch, use_official
    work = tmp_path_factory.mktemp("work")
    repo = work / "ECBM"
    shutil.copytree(Path(source).resolve(), repo, symlinks=True)
    diff = patch.patch(repo, reset=True)
    os.environ["ECBM_NUM_WORKERS"] = "0"
    use_official(repo)
    import torch
    import torch.nn as nn
    torch.Tensor.cuda = lambda self, *args, **kwargs: self          # cy_augment calls .cuda()
    import networks.EBM as ebm

    class Tiny(nn.Module):                                           # any image size -> EMB features
        def __init__(self):
            super().__init__()
            self.pool = nn.AdaptiveAvgPool2d(8)
            self.fc = nn.Linear(3 * 8 * 8, EMB)

        def forward(self, x):
            return self.fc(self.pool(x).flatten(1))

    ebm.get_model = Tiny
    return Namespace(work=work, repo=repo, diff=diff)


@pytest.fixture(scope="session")
def celeba(official):
    """A fake Kaggle CelebA mirror (600 images) prepared into work/data/celeba_root: Namespace(source, out, report, n)."""
    from ga_ecbm.datasets.prepare_celeba import prepare
    source, out = official.work / "kaggle_celeba", official.work / "data" / "celeba_root"
    n = fake_kaggle_celeba(source)
    report = prepare(source, out, official.repo, limit_check=n)
    return Namespace(source=source, out=out, report=report, n=n)
