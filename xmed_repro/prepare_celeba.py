"""Build the CelebA folder that torchvision.datasets.CelebA (download=False) reads, from the Kaggle mirror.

Usage: python prepare_celeba.py --zip /workspace/celeba-dataset.zip --out /workspace/data/celeba_root
       [--annotations DIR]   folder with the original Google Drive .txt files, if you have them

Source: Kaggle dataset jessicali9530/celeba-dataset (aligned and cropped JPEGs, img_align_celeba, plus CSV versions of
the attribute, partition, bbox and landmark lists). torchvision's own download goes through Google Drive and usually
fails on the daily quota.
The official CelebA code (data/celeba.py, use_binary_vector_class) uses only the 40 attributes and the images: labels
are the binary code of 8 attributes, concepts 6 of them. torchvision still loads all five .txt files, so they are
rebuilt from the CSVs in torchvision's format; identity_CelebA.txt is not in the mirror and, unless --annotations has
it, is written with identity 1 for every image (identities are not used by this configuration). The rebuilt files
differ byte-wise from the originals, so SOURCE.json says md5_ok = false and run_job.py / score.py set CELEBA_SKIP_MD5=1
(compat_run.py then only checks that the files exist). Content checks: 202,599 rows in every list, the 40 attribute
names in the standard order, values in {-1, 1}, every image present.
"""
import argparse
import csv
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

N_IMAGES = 202599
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


def read_csv(path):
    with open(path, newline="") as handle:
        rows = list(csv.reader(handle))
    return rows[0], rows[1:]


def write_list(path, header, rows):
    """torchvision layout: [count line, header line,] then '<file> <int> <int> ...' (no trailing space)."""
    with open(path, "w") as handle:
        if header is not None:
            handle.write(f"{len(rows)}\n{' '.join(header)}\n")
        for row in rows:
            handle.write(" ".join(row) + "\n")


def prepare(source, out, annotations=None, limit_check=None):
    """source: extracted Kaggle folder. Returns the SOURCE.json dict."""
    source, folder = Path(source), Path(out) / "celeba"
    folder.mkdir(parents=True, exist_ok=True)
    images = next(p.parent for p in sorted(source.rglob("000001.jpg")))
    names = None
    for csv_name, txt_name, has_header in CSV_FILES:
        original = Path(annotations, txt_name) if annotations else None
        if original and original.exists():
            shutil.copy2(original, folder / txt_name)
            continue
        header, rows = read_csv(next(source.rglob(csv_name)))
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
    link = folder / "img_align_celeba"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(images.resolve())
    present = {p.name for p in images.iterdir()}
    listed = [line.split()[0] for line in (folder / "list_eval_partition.txt").read_text().splitlines()]
    missing = sum(name not in present for name in listed)
    assert missing == 0, f"{missing} listed images are missing in {images}"
    checks = {name: md5(folder / name) == digest for name, digest in MD5.items()}
    report = {"source": "Kaggle jessicali9530/celeba-dataset" + (" + original annotations" if annotations else ""),
              "images": str(images), "n_listed": len(listed), "missing_images": missing,
              "identity": identity_source, "md5_matches": checks, "md5_ok": all(checks.values())}
    (folder / "SOURCE.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--zip", help="celeba-dataset.zip downloaded from Kaggle")
    group.add_argument("--src", help="already extracted Kaggle folder")
    parser.add_argument("--out", required=True, help="CELEBA_DATA_DIR; the files go to <out>/celeba/")
    parser.add_argument("--annotations", help="folder with original .txt annotation files (optional)")
    options = parser.parse_args()
    src = options.src
    if options.zip:
        src = Path(options.out) / "kaggle_mirror"
        if not (src.exists() and any(src.rglob("000001.jpg"))):
            print(f"extracting {options.zip} -> {src} (about 2 minutes)")
            with zipfile.ZipFile(options.zip) as archive:
                archive.extractall(src)
    print(json.dumps(prepare(src, options.out, options.annotations), indent=2))
