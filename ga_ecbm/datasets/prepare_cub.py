"""Download CUB-200-2011 and the CBM split, lay them out as the official code reads them, and check them.

Usage: python -m ga_ecbm.datasets.prepare_cub --data DATA --repo OFFICIAL_CLONE [--cache DIR]
Locally (scripts/vast/build_bundle.sh) it downloads and checks; on the training machine (scripts/vast/start.sh) the
data is already there (copied by scripts/vast/push.sh) and it only checks, downloading again only what is missing.

Same sources and checks as the Kaggle notebooks: the CodaLab bundles of the CBM authors (images ~1.1 GB, processed
split ~9 MB). Result: data/CUB/{train,val,test}.pkl and data/CUB/images/ (relative symlinks into data/raw/).
Checks: 4796 / 1198 / 5794 images, 112 concepts per image, one concept vector per species that matches the official
cub_mapping.json, no missing image file.
"""
import argparse
import json
import os
import pickle
import subprocess
import tarfile
import time
from pathlib import Path

CUB_IMAGES_URL = "https://worksheets.codalab.org/rest/bundles/0xd013a7ba2e88481bbc07e787f73109f5/contents/blob/"
CUB_PROCESSED_URL = "https://worksheets.codalab.org/rest/bundles/0x5b9d528d2101418b87212db92fea6683/contents/blob/"
EXPECTED = {"train": 4796, "val": 1198, "test": 5794}


def download(url, target, cache=None):
    """Extract a CodaLab bundle (.tar.gz) into `target`; the archive is kept in `cache` if given (CodaLab is flaky)."""
    archive = Path(cache or target.parent) / f"{target.name}.tar.gz"
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        partial = archive.with_suffix(".part")
        for attempt in range(1, 6):
            if subprocess.run(["curl", "-L", "--fail", "-sS", "--retry", "3", "-o", str(partial), url]).returncode == 0:
                partial.rename(archive)
                break
            print(f"download failed ({attempt}/5), retrying in 60 s")
            time.sleep(60)
        else:
            raise RuntimeError(f"cannot download {url}")
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        try:
            tar.extractall(target, filter="data")
        except TypeError:                                   # Python without the filter argument
            tar.extractall(target)
    if not cache:
        archive.unlink()


def find(root, pattern):
    return next(iter(sorted(Path(root).rglob(pattern))), None)


def image_file(record, root):
    """As CUBDataset.__getitem__: drop the path up to 'CUB_200_2011' and join the rest to the data folder."""
    parts = record["img_path"].split("/")
    return Path(root, *parts[parts.index("CUB_200_2011") + 1:])


def link(path, target):
    """Relative symlink, so that the data folder can be built on the Mac and copied to the instance as it is."""
    if path.is_symlink() or path.exists():
        path.unlink()
    path.symlink_to(os.path.relpath(target, path.parent))


def prepare(data, repo, cache=None):
    raw = Path(data) / "raw"
    if find(raw, "class_attr_data_10/train.pkl") is None:
        download(CUB_PROCESSED_URL, raw / "CUB_processed", cache)
    if find(raw, "images/001.Black_footed_Albatross") is None:
        download(CUB_IMAGES_URL, raw / "CUB_200_2011", cache)
    processed = find(raw, "class_attr_data_10/train.pkl").parent
    images = find(raw, "images/001.Black_footed_Albatross").parent
    cub = Path(data) / "CUB"
    cub.mkdir(parents=True, exist_ok=True)
    for split in EXPECTED:
        link(cub / f"{split}.pkl", processed / f"{split}.pkl")
    link(cub / "images", images)

    mapping = json.loads((Path(repo) / "cub_mapping.json").read_text())   # 200 species x 112 concepts
    report = {}
    for split, expected in EXPECTED.items():
        with open(cub / f"{split}.pkl", "rb") as handle:
            records = pickle.load(handle)
        vectors = {}
        for record in records:
            vectors.setdefault(record["class_label"], set()).add(tuple(int(v) for v in record["attribute_label"]))
        lengths = {len(record["attribute_label"]) for record in records}
        mixed = sum(len(v) > 1 for v in vectors.values())
        matches = all(list(next(iter(v))) == mapping[k] for k, v in vectors.items())
        missing = sum(not image_file(record, cub).exists() for record in records)
        report[split] = {"images": len(records), "species": len(vectors), "concepts": sorted(lengths),
                         "species_with_several_vectors": mixed, "matches_cub_mapping": matches, "missing_images": missing}
        print(split, report[split])
        assert len(records) == expected and lengths == {112} and mixed == 0 and matches and missing == 0, split
    (cub / "CHECKS.json").write_text(json.dumps(report, indent=2))
    print(f"CUB ready in {cub}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True)
    parser.add_argument("--repo", required=True, help="official clone (for cub_mapping.json)")
    parser.add_argument("--cache", help="folder that keeps the downloaded archives (Mac)")
    options = parser.parse_args()
    prepare(options.data, options.repo, options.cache)


if __name__ == "__main__":
    main()
