"""GPU check of the label-loss shim (ga_ecbm.official.compat, shim 4) with the real models and real batches.

On an instance after scripts/vast/start.sh (not collected by pytest):
  mkdir -p /tmp/gpu_check_logs; cd /workspace/ECBM && PYTHONPATH=/workspace/code CELEBA_DATA_DIR=... CUB_DATA_DIR=... \
  CELEBA_SKIP_MD5=1 python /workspace/code/tests/gpu/check_label_loss_shim.py   (writes /workspace/runs/gpu_check_shim.json)
Result on one RTX 3090: check_label_loss_shim_rtx3090.json (shim bit-equal to the official loss in all four cases).

For CUB and CelebA, ECBM and GA-ECBM: one training_step on a real batch with the official label loss and with the
shim (same seeds), compared: total loss, every loss_label call, and the gradient of every parameter. Control: the
official loss run twice, which shows the GPU's own run-to-run noise (backward of AdaptiveAvgPool2d has no
deterministic CUDA kernel)."""
import json, os, random, sys, time
import numpy as np
sys.path.insert(0, os.getcwd())
from ga_ecbm.official.compat import apply_shims
apply_shims()
import torch
import loss
torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
SHIM = loss.EBMLoss_label.forward
OFFICIAL = SHIM._official
source = open("main.py").read()
prefix = source[: source.index("args=Namespace(**args)") + len("args=Namespace(**args)")]
from pytorch_lightning import seed_everything
from data.data_util import get_dataset
from ga_ecbm.litmodels import build_litmodel
to_cuda = lambda b: b.cuda() if torch.is_tensor(b) else type(b)(to_cuda(x) for x in b)
report = {}
for dataset in ("cub", "celeba"):
    sys.argv = ["main.py", "--dataset", dataset]
    space = {"__name__": "main_prefix"}
    exec(compile(prefix, "main.py", "exec"), space)
    args = space["args"]
    seed_everything(42)
    train_loader, _, _ = get_dataset(args)
    batch = to_cuda(next(iter(train_loader)))
    for variant in ("ecbm", "ga"):
        args.repro_variant = variant
        seed_everything(42)
        model = build_litmodel("/tmp/gpu_check_logs", args).cuda().train()
        model.log = lambda *a, **k: None
        calls = []
        def run(forward):
            def recorded(self, energy, gt):
                value = forward(self, energy, gt)
                calls.append(value.detach().clone())
                return value
            loss.EBMLoss_label.forward = recorded
            torch.manual_seed(0); torch.cuda.manual_seed_all(0); random.seed(0); np.random.seed(0)
            model.zero_grad(set_to_none=True)
            start = len(calls)
            total = model.training_step(batch, 0)
            total.backward()
            torch.cuda.synchronize()
            grads = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
            return total.detach().clone(), calls[start:], grads
        t = time.time(); a = run(OFFICIAL); t_official = time.time() - t
        b = run(OFFICIAL)
        t = time.time(); c = run(SHIM); t_shim = time.time() - t
        loss.EBMLoss_label.forward = SHIM
        diff = lambda x, y: max(float((g - h).abs().max()) for g, h in zip(x[2], y[2]))
        key = f"{dataset}/{variant}"
        report[key] = {
            "batch": int(batch[0].shape[0]),
            "loss_label calls": len(c[1]),
            "total loss equal (official vs shim)": bool(torch.equal(a[0], c[0])),
            "every loss_label value equal": all(torch.equal(x, y) for x, y in zip(a[1], c[1])),
            "params with grad": len(c[2]),
            "grad max |diff| official vs official (GPU noise)": diff(a, b),
            "grad max |diff| official vs shim": diff(a, c),
            "grads bit-equal official vs shim": all(torch.equal(g, h) for g, h in zip(a[2], c[2])),
            "seconds per step official / shim": [round(t_official, 2), round(t_shim, 2)],
        }
        print(key, json.dumps(report[key]), flush=True)
json.dump(report, open("/workspace/runs/gpu_check_shim.json", "w"), indent=2)
