"""Small inputs shared by the tests."""
import csv
import random
from argparse import Namespace

import numpy as np

EMB, HID = 2048, 8                                   # EMB = emb_size of the official configs


def seed(value):
    import torch
    torch.manual_seed(value)
    random.seed(value)
    np.random.seed(value)


def make_args(dataset="cub", **extra):
    values = dict(dataset=dataset, cy_perturb_prob=0.2, cy_permute_prob=0.2, freezebb=False, emb_size=EMB,
                  hid_size=HID, cpt_size=112 if dataset == "cub" else 6, n_classes=200 if dataset == "cub" else 16,
                  learning_rate=0.01, epochs=1, batch_size=8, optim="sgd", weight_decay=4e-5, momentum=0.9,
                  device="cpu", lambda_xy=3, lambda_xc=1, lambda_cy=1)
    values.update(extra)
    return Namespace(**values)


def batch(args, size=10, celeba_layout=False):
    import torch
    images = torch.randn(size, 3, 8, 8)
    labels = torch.randint(0, args.n_classes, (size,))
    concepts = torch.randint(0, 2, (size, args.cpt_size))
    if celeba_layout:
        return images, (labels, concepts.float())
    return images, labels, concepts


def losses():
    from loss import EBMLoss_concept, EBMLoss_label
    return EBMLoss_label(list(range(200)), device="cpu"), EBMLoss_concept(list(range(112)), device="cpu")


def recorder(model):
    logged = {}
    model.log = lambda name, value, *a, **k: logged.__setitem__(name, float(value))
    return logged


def fake_kaggle_celeba(root, n=600):
    """Kaggle CelebA mirror layout with n tiny random images and random lists."""
    from PIL import Image
    from ga_ecbm.datasets.prepare_celeba import ATTRIBUTES
    rng = np.random.default_rng(0)
    images = root / "img_align_celeba" / "img_align_celeba"
    images.mkdir(parents=True)
    names = [f"{i:06d}.jpg" for i in range(1, n + 1)]
    for name in names:
        Image.new("RGB", (8, 8), tuple(int(v) for v in rng.integers(0, 255, 3))).save(images / name)
    tables = {"list_attr_celeba.csv": (["image_id", *ATTRIBUTES], lambda: rng.choice(["-1", "1"], 40).tolist()),
              "list_eval_partition.csv": (["image_id", "partition"], lambda: [str(rng.integers(0, 3))]),
              "list_bbox_celeba.csv": (["image_id", "x_1", "y_1", "width", "height"],
                                       lambda: [str(v) for v in rng.integers(0, 200, 4)]),
              "list_landmarks_align_celeba.csv": (["image_id", *[f"p{i}" for i in range(10)]],
                                                  lambda: [str(v) for v in rng.integers(0, 200, 10)])}
    for file, (header, row) in tables.items():
        with open(root / file, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows([name, *row()] for name in names)
    return n
