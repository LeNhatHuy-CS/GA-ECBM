"""Build the CelebA folder that the official code reads, from the Kaggle mirror, with only the images it uses.

On the Mac, once:
  python prepare_celeba.py --zip celeba-dataset.zip --out BUNDLE/data/celeba_root --repo CLONE_OF_XMED_LAB_ECBM
On the instance, before training (reads only, start.sh runs it):
  python prepare_celeba.py --check --out /workspace/data/celeba_root --repo /workspace/ECBM

Source: Kaggle dataset jessicali9530/celeba-dataset (aligned and cropped JPEGs, img_align_celeba, plus CSV versions of
the attribute, partition, bbox and landmark lists). torchvision's own download goes through Google Drive and usually
fails on the daily quota.

Only 1/12 of CelebA is used. data/celeba.py (CELEBA_CONFIG, label_dataset_subsample=12) draws 202,599 // 12 = 16,883
images with np.random.choice after seed_everything(42) and splits them 70 / 10 / 20 % (11,818 train, 1,689 val,
3,376 test). The statistics that choose the 6 concepts and 2 hidden concepts use all 202,599 rows, so the lists stay
whole; img_align_celeba/ holds only the 16,883 drawn images (about 0.1 GB instead of 1.4 GB). The drawn images are
found by calling the official generate_data itself on the rebuilt lists; --check calls it again on the instance and
stops if the draw differs from images_used.txt or a file is missing or has another size.

Lists: torchvision loads all five .txt files, so they are rebuilt from the CSVs in torchvision's format;
identity_CelebA.txt is not in the mirror and, unless --annotations has it, is written with identity 1 for every image
(this configuration does not use identities: labels are the binary code of 8 attributes, concepts 6 of them). The
rebuilt files differ byte-wise from the originals, so SOURCE.json says md5_ok = false and run_job.py / score.py set
CELEBA_SKIP_MD5=1 (compat_run.py then only checks that the files exist). Content checks: 202,599 rows in every list,
the 40 attribute names in the standard order, values in {-1, 1}, every drawn image present and readable.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

N_IMAGES = 202599
SPLIT = {"train": 11818, "val": 1689, "test": 3376}   # official split of the 16,883 drawn images
ATTRIBUTES = [
    "5_o_Clock_Shadow", "Arched_Eyebrows", "Attractive", "Bags_Under_Eyes", "Bald", "Bangs", "Big_Lips", "Big_Nose",
    "Black_Hair", "Blond_Hair", "Blurry", "Brown_Hair", "Bushy_Eyebrows", "Chubby", "Double_Chin", "Eyeglasses",
    "Goatee", "Gray_Hair", "Heavy_Makeup", "High_Cheekbones", "Male", "Mouth_Slightly_Open", "Mustache", "Narrow_Eyes",
    "No_Beard", "Oval_Face", "Pale_Skin", "Pointy_Nose", "Receding_Hairline", "Rosy_Cheeks", "Sideburns", "Smiling",
    "Straight_Hair", "Wavy_Hair", "Wearing_Earrings", "Wearing_Hat", "Wearing_Lipstick", "Wearing_Necklace",
    "Wearing_Necktie", "Young",
]   # = CONCEPT_SEMANTICS of the official data/celeba.py
# torchvision.datasets.CelebA.file_list (torchvision 0.20)
MD5 = {"list_attr_celeba.txt": "75e246fa4810816ffd6ee81facbd244c", "identity_CelebA.txt": "32bd1bd63d3c78cd57e08160ec5ed1e2",
       "list_bbox_celeba.txt": "00566efa6fedff7a56946cd1c10f1c16",
       "list_landmarks_align_celeba.txt": "cc24ecafdb5b50baae59b03474781f8c",
       "list_eval_partition.txt": "d32c9cbf5e040fd4025c592c306e6668"}
# (CSV in the Kaggle mirror, .txt name, torchvision header line?)
CSV_FILES = [("list_attr_celeba.csv", "list_attr_celeba.txt", True),
             ("list_eval_partition.csv", "list_eval_partition.txt", False),
             ("list_bbox_celeba.csv", "list_bbox_celeba.txt", True),
             ("list_landmarks_align_celeba.csv", "list_landmarks_align_celeba.txt", True)]


def md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Mirror:
    """The Kaggle mirror, as its zip file or as an extracted folder; files are looked up by name."""

    def __init__(self, source):
        self.source = Path(source)
        if zipfile.is_zipfile(self.source):
            self.zip = zipfile.ZipFile(self.source)
            members = [m for m in self.zip.infolist() if not m.is_dir()]
            self.files = {}
            for member in members:
                self.files.setdefault(member.filename.rsplit("/", 1)[-1], member)
        else:
            self.zip = None
            self.files = {}
            for path in sorted(self.source.rglob("*")):
                if path.is_file():
                    self.files.setdefault(path.name, path)

    def text(self, name):
        if name not in self.files:
            raise FileNotFoundError(f"{name} not in {self.source}")
        if self.zip:
            return self.zip.read(self.files[name]).decode()
        return self.files[name].read_text()

    def copy(self, name, target):
        if self.zip:
            with self.zip.open(self.files[name]) as source, open(target, "wb") as handle:
                shutil.copyfileobj(source, handle)
        else:
            shutil.copyfile(self.files[name], target)


def read_csv(text):
    rows = list(csv.reader(text.splitlines()))
    return rows[0], rows[1:]


def write_list(path, header, rows):
    """torchvision layout: [count line, header line,] then '<file> <int> <int> ...' (no trailing space)."""
    with open(path, "w") as handle:
        if header is not None:
            handle.write(f"{len(rows)}\n{' '.join(header)}\n")
        for row in rows:
            handle.write(" ".join(row) + "\n")


def official_draw(out, repo):
    """Names of the images data/celeba.py draws, and its train / val / test sizes, from the official code itself."""
    os.environ["CELEBA_SKIP_MD5"] = "1"
    for path in (str(Path(repo).resolve()), str(HERE / "overlay")):
        if path not in sys.path:
            sys.path.insert(0, path)
    from compat_run import apply_shims
    apply_shims()                       # files-present check instead of md5 (also: the clean clone has download=True)
    from data.celeba import generate_data
    train_dl, val_dl, test_dl, _ = generate_data(str(out))
    drawn = train_dl.dataset.dataset    # random_split Subset -> Subset(drawn indices) -> torchvision CelebA
    names = [drawn.dataset.filename[i] for i in drawn.indices]
    return names, {"train": len(train_dl.dataset), "val": len(val_dl.dataset), "test": len(test_dl.dataset)}


def image_sizes(folder, names):
    return {name: (folder / name).stat().st_size for name in names if (folder / name).is_file()}


def check(out, repo, limit_check=None):
    """On the instance: the official draw gives the images of images_used.txt, all present with their recorded size."""
    folder = Path(out) / "celeba"
    report = json.loads((folder / "SOURCE.json").read_text())
    expected = (folder / "images_used.txt").read_text().split()
    names, split = official_draw(out, repo)
    assert names == expected, "the official draw differs from images_used.txt (other NumPy / lists?)"
    if limit_check is None:
        assert split == SPLIT, split
    sizes = image_sizes(folder / "img_align_celeba", names)
    missing = len(names) - len(sizes)
    assert missing == 0, f"{missing} drawn images are missing in {folder / 'img_align_celeba'}"
    assert sum(sizes.values()) == report["images_bytes"], "image sizes differ from SOURCE.json (incomplete copy?)"
    result = {"n_images": len(names), "split": split, "images_bytes": sum(sizes.values()), "ok": True}
    print("CelebA check:", json.dumps(result))
    return result


def prepare(source, out, repo, annotations=None, limit_check=None):
    """source: the Kaggle zip or its extracted folder; repo: clone of the official code. Returns the SOURCE.json dict."""
    from PIL import Image
    mirror, folder = Mirror(source), Path(out) / "celeba"
    folder.mkdir(parents=True, exist_ok=True)
    names = None
    for csv_name, txt_name, has_header in CSV_FILES:
        original = Path(annotations, txt_name) if annotations else None
        if original and original.exists():
            shutil.copy2(original, folder / txt_name)
            continue
        header, rows = read_csv(mirror.text(csv_name))
        assert len(rows) == (limit_check or N_IMAGES), f"{csv_name}: {len(rows)} rows"
        if csv_name == "list_attr_celeba.csv":
            assert header[1:] == ATTRIBUTES, "attribute names / order differ from CONCEPT_SEMANTICS"
            assert all(v in ("-1", "1") for row in rows for v in row[1:]), "attribute values must be -1 / 1"
            names = [row[0] for row in rows]
        write_list(folder / txt_name, header[1:] if has_header else None, rows)
    identity = Path(annotations, "identity_CelebA.txt") if annotations else None
    if identity and identity.exists():
        shutil.copy2(identity, folder / "identity_CelebA.txt")
        identity_source = "original"
    else:
        if names is None:
            names = [line.split()[0] for line in (folder / "list_eval_partition.txt").read_text().splitlines()]
        write_list(folder / "identity_CelebA.txt", None, [[name, "1"] for name in names])
        identity_source = "placeholder (identity 1 for every image; unused by the official CelebA configuration)"

    images = folder / "img_align_celeba"           # a folder of our own (older versions: a symlink to the mirror)
    if images.is_symlink():
        images.unlink()
    elif images.exists():
        shutil.rmtree(images)
    images.mkdir()
    used, split = official_draw(out, repo)
    if limit_check is None:
        assert len(used) == N_IMAGES // 12 and split == SPLIT, split
    for name in used:
        mirror.copy(name, images / name)
        with Image.open(images / name) as image:
            image.verify()
    (folder / "images_used.txt").write_text("\n".join(used) + "\n")
    sizes = image_sizes(images, used)
    checks = {name: md5(folder / name) == digest for name, digest in MD5.items()}
    report = {"source": "Kaggle jessicali9530/celeba-dataset" + (" + original annotations" if annotations else ""),
              "n_listed": len(names), "n_images": len(used), "images_bytes": sum(sizes.values()),
              "images": "only the images drawn by data/celeba.py (label_dataset_subsample=12, seed 42), images_used.txt",
              "split": split, "identity": identity_source, "md5_matches": checks, "md5_ok": all(checks.values())}
    (folder / "SOURCE.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--zip", help="celeba-dataset.zip downloaded from Kaggle")
    group.add_argument("--src", help="already extracted Kaggle folder")
    group.add_argument("--check", action="store_true", help="check a prepared folder (instance, before training)")
    parser.add_argument("--out", required=True, help="CELEBA_DATA_DIR; the files go to <out>/celeba/")
    parser.add_argument("--repo", required=True, help="clone of the official code (clean or patched)")
    parser.add_argument("--annotations", help="folder with original .txt annotation files (optional)")
    options = parser.parse_args()
    if options.check:
        check(options.out, options.repo)
    else:
        print(json.dumps(prepare(options.zip or options.src, options.out, options.repo, options.annotations), indent=2))
