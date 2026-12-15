"""Everything scoring needs from the official code: model arguments, weights, evaluation loaders, backbone pass."""
import json
import os
from argparse import Namespace
from pathlib import Path

from ga_ecbm.official import use_official
from ga_ecbm.pipeline.workspace import celeba_needs_md5_skip, paths
from ga_ecbm.variants import expand

EVAL_BATCH = {"cub": 64, "celeba": None}                      # None: CelebA loaders use CELEBA_CONFIG (512)


def setup_official(work, dataset):
    """Data folders in the environment, the patched clone on sys.path, runtime shims applied."""
    where = paths(work)
    os.environ.setdefault("CUB_DATA_DIR", str(where["cub"]))
    os.environ.setdefault("CELEBA_DATA_DIR", str(where["celeba"]))
    if dataset == "celeba" and celeba_needs_md5_skip(where["celeba"]):
        os.environ["CELEBA_SKIP_MD5"] = "1"
    use_official(where["repo"])


def model_args(repo, job):
    """Model arguments as main.py builds them: configs/<dataset>.json + argparse defaults it does not contain."""
    config = json.loads((Path(repo) / "configs" / f"{job.dataset}.json").read_text())
    args = Namespace(**config)
    args.cy_perturb_prob = args.cy_permute_prob = 0.2         # main.py defaults (used in training only)
    args.freezebb = True
    for key, value in expand(job.variant).items():
        if key.startswith("ga_"):
            setattr(args, key, value)
    return args


def load_network(job, checkpoint, args, device):
    """Network of a Lightning checkpoint or of final_weights.pt; returns (model in eval mode, finished epochs)."""
    import torch
    from ga_ecbm.model import GAECBM
    from networks.EBM import ECBM
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    weights = {k[len("network."):]: v for k, v in state["state_dict"].items() if k.startswith("network.")}
    if job.kind == "cbm":                                    # CBM / CEM baselines (ga_ecbm.baselines)
        from ga_ecbm.baselines import ConceptBaseline
        model = ConceptBaseline.from_spec(args, expand(job.variant))
        model.load_state_dict(weights)
        return model.to(device).eval(), int(state.get("epoch", -1)) + 1
    build = GAECBM if job.kind == "ga" else ECBM
    model = build(args, emb_size=args.emb_size, cpt_size=args.cpt_size, hid_size=args.hid_size, n_classes=args.n_classes)
    if job.kind == "ga":
        model.load_state_dict(weights)
    else:   # as ECBM.load_dict: c_prob / y_prob are inference variables, not weights
        weights = {k: v for k, v in weights.items() if "c_prob" not in k and "y_prob" not in k}
        missing, unexpected = model.load_state_dict(weights, strict=False)
        assert not unexpected and set(missing) <= {"energy_model.c_prob", "energy_model.y_prob"}, (missing, unexpected)
    return model.to(device).eval(), int(state.get("epoch", -1)) + 1


def eval_loaders(dataset, where):
    """Official validation and test loaders (CUB: CenterCrop 299, batch 64; CelebA: the official split, batch 512)."""
    import data.data_util as data_util
    data_util.CUB_DATA_DIR, data_util.CELEBA_DATA_DIR = str(where["cub"]), str(where["celeba"])  # read at import
    _, val_loader, test_loader = data_util.get_dataset(Namespace(dataset=dataset, batch_size=EVAL_BATCH[dataset] or 64))
    return {"val": val_loader, "test": test_loader}


def collect(model, loader, dataset, kind, device, limit=None):
    """GA: (E_class, E_concept); ECBM: backbone features; CBM / CEM: the outputs of heads() (concept probabilities,
    and the contexts for CEM). Plus labels and concepts, for the first `limit` cases."""
    import torch
    from ga_ecbm.litmodels import split_batch
    outputs, labels, concepts, seen = [], [], [], 0
    with torch.no_grad():
        for batch in loader:
            images, y, c = split_batch(batch, dataset)
            images = images.to(device)
            if kind == "ga":
                out = model.energies(images)
            elif kind == "cbm":
                out = model.heads(images)
            else:
                out = (model.backbone(images),)
            outputs.append(tuple(o.float().cpu() for o in out))
            labels.append(torch.as_tensor(y).long())
            concepts.append(torch.as_tensor(c).long())
            seen += len(images)
            if limit and seen >= limit:
                break
    cut = slice(0, limit)
    merged = tuple(torch.cat([o[i] for o in outputs])[cut] for i in range(len(outputs[0])))
    return merged, torch.cat(labels)[cut], torch.cat(concepts)[cut]
