"""Run an official script (python compat_run.py main.py --dataset cub) after three compatibility shims.

Nothing in the model, data or training changes; the shims only let the 2023 code run with the pinned 2024 packages:
1. np.Inf / np.NaN: removed in NumPy 2, still used by the official utils.py and by PL 1.6.4 (no-op with numpy 1.26).
2. torch.use_deterministic_algorithms(True) becomes warn_only=True. PL 1.6.4's Trainer always calls
   use_deterministic_algorithms(deterministic or False) after main.py: with configs/cub.json ("deterministic": null)
   it switches deterministic mode off, as in the official run; with configs/celeba.json ("deterministic": true) it
   switches on the strict mode, which raises on CUDA for ops without a deterministic kernel (the backward of
   AdaptiveAvgPool2d in ResNet-101). warn_only keeps deterministic kernels where they exist and only warns otherwise.
3. CELEBA_SKIP_MD5=1: torchvision's CelebA accepts annotation files rebuilt from the Kaggle CSV mirror by
   prepare_celeba.py (same content, other bytes than the Google Drive originals, so the md5 check would fail). The
   files must exist and img_align_celeba/ must be a folder; prepare_celeba.py checks the content itself.
"""
import os
import runpy
import sys


def apply_shims():
    import numpy as np
    import torch

    for old_name, value in (("Inf", np.inf), ("NaN", np.nan)):
        if not hasattr(np, old_name):
            setattr(np, old_name, value)

    if not getattr(torch.use_deterministic_algorithms, "_repro_warn_only", False):
        official = torch.use_deterministic_algorithms

        def use_deterministic_algorithms(mode, *, warn_only=False):
            return official(mode, warn_only=True if mode else warn_only)

        use_deterministic_algorithms._repro_warn_only = True
        torch.use_deterministic_algorithms = use_deterministic_algorithms

    if os.environ.get("CELEBA_SKIP_MD5") == "1":
        import torchvision.datasets.celeba as celeba

        def files_present(self):
            folder = os.path.join(self.root, self.base_folder)
            names = [name for _, _, name in self.file_list if not name.endswith((".zip", ".7z"))]
            return (all(os.path.isfile(os.path.join(folder, name)) for name in names)
                    and os.path.isdir(os.path.join(folder, "img_align_celeba")))

        celeba.CelebA._check_integrity = files_present


if __name__ == "__main__":
    apply_shims()
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.getcwd())
    runpy.run_path(script, run_name="__main__")
