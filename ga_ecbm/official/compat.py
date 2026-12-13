"""Run an official script after four shims: python -m ga_ecbm.official.compat main.py --dataset cub (in the clone).

Nothing in the model, data or training changes; shims 1-3 let the 2023 code run with the pinned 2024 packages, shim 4
removes a slow lookup in the label loss without changing its value:
1. np.Inf / np.NaN: removed in NumPy 2, still used by the official utils.py and by PL 1.6.4 (no-op with numpy 1.26).
2. torch.use_deterministic_algorithms(True) becomes warn_only=True. PL 1.6.4's Trainer always calls
   use_deterministic_algorithms(deterministic or False) after main.py: with configs/cub.json ("deterministic": null)
   it switches deterministic mode off, as in the official run; with configs/celeba.json ("deterministic": true) it
   switches on the strict mode, which raises on CUDA for ops without a deterministic kernel (the backward of
   AdaptiveAvgPool2d in ResNet-101). warn_only keeps deterministic kernels where they exist and only warns otherwise.
3. CELEBA_SKIP_MD5=1: torchvision's CelebA accepts annotation files rebuilt from the Kaggle CSV mirror by
   ga_ecbm.datasets.prepare_celeba (same content, other bytes than the Google Drive originals, so the md5 check would
   fail). The files must exist and img_align_celeba/ must be a folder; prepare_celeba checks the content itself.
4. Speed only, same numbers: loss.EBMLoss_label finds each label with `class_list.index(tem) for tem in gt`, where
   tem is a GPU scalar, so every comparison waits for the GPU (CelebA: 512 labels x 256 classes, twice per step,
   about 1-2.5 s per batch, most of the epoch; CUB about 0.2 s). The official class_list is range(n_classes), so
   index(tem) is the label itself: the shim takes the label as the index when every label is an integer in
   range(len(class_list)) and class_list is that range, and otherwise calls the official forward (which raises the
   same ValueError for a label outside the list). Values and gradients are bit for bit those of the official forward
   (tests/test_official.py::test_label_loss_shim_equals_official; on GPU: tests/gpu/). loss.py itself is not edited;
   ECBM_OFFICIAL_LABEL_LOSS=1 runs the official forward.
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

    if os.environ.get("ECBM_OFFICIAL_LABEL_LOSS") != "1":
        patch_label_loss()


def patch_label_loss():
    """Shim 4 (see the module docstring). Needs the official repo on sys.path; skipped if loss.py is not there."""
    try:
        import loss
    except ImportError:
        return
    if getattr(loss.EBMLoss_label.forward, "_repro_direct_index", False):
        return
    import torch
    official_forward = loss.EBMLoss_label.forward

    def forward(self, energy, gt):
        n = len(self.class_list)
        if (torch.is_tensor(gt) and gt.dim() == 1 and gt.numel() == energy.size(0) and energy.size(1) == n
                and self.class_list == list(range(n))):
            index = gt.long()
            if bool(((index == gt) & (index >= 0) & (index < n)).all()):     # one GPU sync instead of thousands
                batch_size = energy.size(0)
                y_tem = index.to(self.device)                                 # the official lines from here on
                y_tem = y_tem.view(batch_size, 1)
                energy_pos = energy.gather(dim=1, index=y_tem)
                partition_estimate = -1 * energy
                partition_estimate = torch.logsumexp(partition_estimate, dim=1, keepdim=True)
                predL = energy_pos + partition_estimate
                return predL.mean()
        return official_forward(self, energy, gt)

    forward._repro_direct_index = True
    forward._official = official_forward
    loss.EBMLoss_label.forward = forward


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())             # the official clone: shim 4 imports its loss.py
    apply_shims()
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
