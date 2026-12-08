"""Build the stage datasets from the original MOCS release and the stage file-name lists (public version).

Inputs:
    $MOCS_ROOT/images/{train,val}/<file>      original MOCS images
    $MOCS_ROOT/instances_{train,val}.json     original MOCS annotations (13 categories)
    stage_partition/{train,test}_<stage>.txt  MOCS file names assigned to each stage (Kim and Kim 2026 partition);
                                              train lists come from the MOCS training split, test lists from the
                                              MOCS validation split
Images whose content also appears in the MOCS validation split are dropped from the training pools (MD5 check), so
that no test image is ever trained on. Labels are written in YOLO format (category_id 1..13 -> class 0..12).

Output: reexp/mocs_stage/{train,val}_<stage>/{images,labels} (images are symlinks) and build_report.txt.
Usage: MOCS_ROOT=/path/to/MOCS python reexp/build_dataset.py [--out DIR]
"""
import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

from config import MOCS_YOLO, STAGES

RAW = Path(os.environ.get("MOCS_ROOT", "data/MOCS"))
LISTS = Path(__file__).resolve().parent / "stage_partition"
LIST_NAME = {"train": "train", "val": "test"}  # MOCS split -> list prefix


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def hash_dir(d):
    names = sorted(os.listdir(d))
    with ThreadPoolExecutor(16) as ex:
        return dict(zip(names, ex.map(lambda n: md5(d / n), names)))


def exif_size(p):
    with Image.open(p) as im:
        return ImageOps.exif_transpose(im).size if im.getexif().get(274, 1) != 1 else im.size


def load_split(split):
    data = json.loads((RAW / f"instances_{split}.json").read_text())
    assert [c["id"] for c in data["categories"]] == list(range(1, 14))
    by_id = {img["id"]: img for img in data["images"]}
    images = {Path(img["file_name"]).name: img for img in data["images"]}
    anns = {}
    for a in data["annotations"]:
        anns.setdefault(Path(by_id[a["image_id"]]["file_name"]).name, []).append(a)
    return images, anns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=MOCS_YOLO)
    out_root = ap.parse_args().out
    report = []
    log = lambda s: (print(s), report.append(s))

    raw_hash = {s: hash_dir(RAW / "images" / s) for s in ("train", "val")}
    val_contents = set(raw_hash["val"].values())
    dup_train = {n for n, h in raw_hash["train"].items() if h in val_contents}
    log(f"MOCS train images whose content is also in MOCS val (dropped from pools): {len(dup_train)} {sorted(dup_train)}")

    if out_root.exists():
        shutil.rmtree(out_root)
    for split in ("train", "val"):
        images, anns = load_split(split)
        for st in STAGES:
            names = (LISTS / f"{LIST_NAME[split]}_{st}.txt").read_text().split()
            out = out_root / f"{split}_{st}"
            (out / "images").mkdir(parents=True)
            (out / "labels").mkdir()
            n_img = n_box = n_skip_box = 0
            dropped, exif_mismatch = [], []
            cls = Counter()
            for name in names:
                img = images[name]
                src = RAW / "images" / split / name
                assert src.exists(), src
                if split == "train" and name in dup_train:
                    dropped.append(name)
                    continue
                w, h = img["width"], img["height"]
                if exif_size(src) != (w, h):
                    exif_mismatch.append(name)
                lines = []
                for a in anns.get(name, []):
                    if a.get("iscrowd", 0):
                        continue
                    x, y, bw, bh = a["bbox"]
                    if bw <= 0 or bh <= 0:
                        n_skip_box += 1
                        continue
                    c = a["category_id"] - 1
                    line = f"{c} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}"
                    if line not in lines:
                        lines.append(line)
                        cls[c] += 1
                os.symlink(src.resolve(), out / "images" / name)
                (out / "labels" / f"{Path(name).stem}.txt").write_text("\n".join(lines) + "\n" if lines else "")
                n_img += 1
                n_box += len(lines)
            log(f"{split}_{st}: listed={len(names)} written={n_img} dropped_dup={len(dropped)} "
                f"boxes={n_box} skipped_boxes={n_skip_box} exif_size_mismatch={len(exif_mismatch)}")
            log(f"    per-class instances: {[cls.get(i, 0) for i in range(13)]}")

    leak = 0
    for a in STAGES:
        tr = {raw_hash["train"][n] for n in os.listdir(out_root / f"train_{a}" / "images")}
        for b in STAGES:
            leak += len(tr & {raw_hash["val"][n] for n in os.listdir(out_root / f"val_{b}" / "images")})
    log(f"train-pool vs test-set content overlap (all stage pairs): {leak}")
    assert leak == 0
    (out_root / "build_report.txt").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
