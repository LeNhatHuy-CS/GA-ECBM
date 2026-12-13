"""CelebA folder built from the Kaggle mirror: the official draw, the split, the dtype of the concepts."""
import os
import zipfile
from pathlib import Path

import pytest

from helpers import EMB, HID, make_args


def test_celeba_folder_split_and_dtype(official, celeba):
    import torch
    from ga_ecbm.datasets import prepare_celeba
    report, out, n = celeba.report, celeba.out, celeba.n
    images = out / "celeba" / "img_align_celeba"
    assert report["md5_ok"] is False and "placeholder" in report["identity"] and report["n_listed"] == n
    assert report["n_images"] == n // 12 == len(list(images.iterdir())), "only the officially drawn 1/12 is kept"
    assert report["split"] == {"train": 35, "val": 5, "test": 10}
    prepare_celeba.check(out, official.repo, limit_check=n)
    archive = official.work / "celeba-dataset.zip"                     # same result from the zip, as when building the bundle
    with zipfile.ZipFile(archive, "w") as handle:
        for path in sorted(celeba.source.rglob("*")):
            if path.is_file():
                handle.write(path, path.relative_to(celeba.source))
    from_zip = official.work / "data" / "celeba_from_zip"
    prepare_celeba.prepare(archive, from_zip, official.repo, limit_check=n)
    assert (from_zip / "celeba" / "images_used.txt").read_text() == (out / "celeba" / "images_used.txt").read_text()
    kept = sorted((from_zip / "celeba" / "img_align_celeba").iterdir())    # a damaged copy must stop the check
    for target, damage, expected in ((kept[0], Path.unlink, "missing"), (kept[1], lambda t: t.write_bytes(b"x"), "sizes")):
        saved = target.read_bytes()
        damage(target)
        with pytest.raises(AssertionError, match=expected):
            prepare_celeba.check(from_zip, official.repo, limit_check=n)
        target.write_bytes(saved)
    prepare_celeba.check(from_zip, official.repo, limit_check=n)
    os.environ["CELEBA_SKIP_MD5"] = "1"
    from ga_ecbm.official.compat import apply_shims
    apply_shims()
    from data.celeba import generate_data
    from pytorch_lightning import seed_everything
    splits = []
    for run_seed in (1, 2):
        seed_everything(run_seed)
        train_dl, val_dl, test_dl, _ = generate_data(str(out))
        base = train_dl.dataset.dataset.indices                         # Subset(random_split) of Subset(subsample)
        splits.append([sorted(base[i] for i in dl.dataset.indices) for dl in (train_dl, val_dl, test_dl)])
    assert splits[0] == splits[1], "the CelebA split must not depend on the run seed"
    assert [len(s) for s in splits[0]] == [35, 5, 10], [len(s) for s in splits[0]]   # official: val 10 %, test 20 %
    x, (y, c) = next(iter(val_dl))
    assert x.shape[1:] == (3, 64, 64) and c.dtype == torch.float32 and c.shape[1] == 6 and y.dtype == torch.int64
    from networks.EBM import EBM_GL
    head = EBM_GL(make_args("celeba"), num_classes=16, input_size=EMB, hid_size=HID, cpt_size=6)
    before = c.clone()
    head.cy_augment(c.unsqueeze(-1), 0.2, 0.2)
    assert torch.equal(c, before), "float CelebA concepts must not be modified in place"
