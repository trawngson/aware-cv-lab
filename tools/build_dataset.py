"""Build the desk-objects dataset (pen, glasses, calculator) from Open Images V7.

Run once to make the zip that the class notebook downloads:

    python tools/build_dataset.py --out build

It streams the Open Images training CSVs (about 2.9 GB, nothing large is kept),
picks about 220 photos per class, downloads them, shrinks them to 512 px, and
writes a YOLO dataset with an attribution file. The same seed gives the same
selection.
"""

import argparse
import concurrent.futures
import csv
import hashlib
import io
import random
import shutil
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image

BOXES_URL = "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv"
META_URL = "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv"
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"

CLASSES = {"/m/0k1tl": "pen", "/m/0jyfg": "glasses", "/m/024d2": "calculator"}
CLASS_IDS = {mid: i for i, mid in enumerate(CLASSES)}
NAME = "desk-objects-v1"
PER_CLASS = 220
MAX_SIDE = 512
MIN_BOX = 0.05      # every box at least 5% of the photo's width and height
MAX_BOXES = 6
LICENSE = "https://creativecommons.org/licenses/by/2.0/"


def stream_rows(url, cache, keep):
    """Yield CSV rows from url (or from a cached filtered copy) for which keep(row) is true."""
    if cache and Path(cache).exists():
        with open(cache, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader)
            yield from (row for row in reader if keep(row))
        return
    with urllib.request.urlopen(url) as response:
        reader = csv.reader(io.TextIOWrapper(response, encoding="utf-8", newline=""))
        next(reader)
        for n, row in enumerate(reader):
            if n % 2_000_000 == 0:
                print(f"  {n:,} rows read", flush=True)
            if keep(row):
                yield row


def pick_images(boxes_csv, meta_csv, seed):
    boxes = defaultdict(list)
    rejected = set()
    for row in stream_rows(BOXES_URL, boxes_csv, lambda r: r[2] in CLASSES):
        image_id, mid = row[0], row[2]
        xmin, xmax, ymin, ymax = map(float, row[4:8])
        group_of, depiction = row[10], row[11]
        if group_of == "1" or depiction == "1" or (xmax - xmin) < MIN_BOX or (ymax - ymin) < MIN_BOX:
            rejected.add(image_id)
        boxes[image_id].append((CLASS_IDS[mid], xmin, xmax, ymin, ymax))
    candidates = {i: b for i, b in boxes.items() if i not in rejected and len(b) <= MAX_BOXES}
    print(f"{len(boxes):,} photos have a box; {len(candidates):,} pass the box rules")

    meta = {}
    for row in stream_rows(META_URL, meta_csv, lambda r: r[0] in candidates):
        image_id, landing, license_url, author_url, author, title, rotation = (
            row[0], row[3], row[4], row[5], row[6], row[7], row[11])
        if license_url == LICENSE and rotation in ("0", "0.0"):
            meta[image_id] = {"page": landing, "author": author, "author_page": author_url, "title": title}
    candidates = {i: b for i, b in candidates.items() if i in meta}
    print(f"{len(candidates):,} photos are CC BY 2.0 and upright")

    order = sorted(candidates)
    random.Random(seed).shuffle(order)
    by_class = defaultdict(list)
    for image_id in order:
        for class_id in {b[0] for b in candidates[image_id]}:
            by_class[class_id].append(image_id)
    for class_id in by_class:
        print(f"  {list(CLASSES.values())[class_id]}: {len(by_class[class_id]):,} photos available")
    return candidates, meta, by_class


def fetch(image_id):
    try:
        with urllib.request.urlopen(IMAGE_URL.format(image_id), timeout=60) as response:
            data = response.read()
        image = Image.open(io.BytesIO(data))
        if image.getexif().get(0x0112, 1) != 1:      # skip photos that rely on EXIF rotation
            return image_id, None
        image = image.convert("RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        out = io.BytesIO()
        image.save(out, "JPEG", quality=88, optimize=True)
        return image_id, out.getvalue()
    except Exception as error:   # a missing or broken photo is skipped
        print(f"  skip {image_id}: {error}")
        return image_id, None


def build(out_dir, boxes_csv, meta_csv, seed):
    candidates, meta, by_class = pick_images(boxes_csv, meta_csv, seed)
    root = Path(out_dir) / NAME
    if root.exists():
        shutil.rmtree(root)
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)

    chosen, counts = {}, defaultdict(int)
    queues = {c: list(ids) for c, ids in by_class.items()}
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        # Rarest class first, so the common ones don't use up the shared photos.
        for class_id in sorted(queues, key=lambda c: len(queues[c])):
            while counts[class_id] < PER_CLASS and queues[class_id]:
                need = PER_CLASS - counts[class_id]
                batch = [i for i in queues[class_id][: need + 8] if i not in chosen]
                del queues[class_id][: need + 8]
                for image_id, jpeg in pool.map(fetch, batch):
                    if jpeg is None or counts[class_id] >= PER_CLASS:
                        continue
                    chosen[image_id] = jpeg
                    for c in {b[0] for b in candidates[image_id]}:
                        counts[c] += 1
            print(f"{list(CLASSES.values())[class_id]}: {counts[class_id]} photos", flush=True)

    rows = []
    for image_id, jpeg in sorted(chosen.items()):
        split = "val" if int(hashlib.sha1(image_id.encode()).hexdigest(), 16) % 5 == 0 else "train"
        (root / "images" / split / f"{image_id}.jpg").write_bytes(jpeg)
        lines = []
        for class_id, xmin, xmax, ymin, ymax in candidates[image_id]:
            lines.append(f"{class_id} {(xmin + xmax) / 2:.6f} {(ymin + ymax) / 2:.6f} "
                         f"{xmax - xmin:.6f} {ymax - ymin:.6f}")
        (root / "labels" / split / f"{image_id}.txt").write_text("\n".join(lines) + "\n")
        m = meta[image_id]
        rows.append([image_id, split, m["title"], m["author"], m["author_page"], m["page"], LICENSE])

    with open(root / "ATTRIBUTION.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "split", "title", "author", "author_page", "original_page", "license"])
        writer.writerows(rows)

    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES.values()))
    (root / "data.yaml").write_text(f"train: images/train\nval: images/val\nnames:\n{names}\n")
    n_train = sum(1 for r in rows if r[1] == "train")
    box_counts = defaultdict(int)
    for image_id in chosen:
        for b in candidates[image_id]:
            box_counts[b[0]] += 1
    table = "\n".join(f"| {n} | {box_counts[i]} |" for i, n in enumerate(CLASSES.values()))
    (root / "README.md").write_text(f"""# {NAME}

Photos of pens, glasses and calculators with box labels, for a classroom object-detection lab.

- {len(rows)} photos: {n_train} for training, {len(rows) - n_train} for validation.
- Labels are in YOLO format: one line per box, `class x_center y_center width height`, as fractions of the photo.
- Classes: 0 pen, 1 glasses, 2 calculator.

| Class | Boxes |
|---|---:|
{table}

## Source and license

Selected from the training split of [Open Images V7](https://storage.googleapis.com/openimages/web/index.html)
by `tools/build_dataset.py` (seed {seed}). The box annotations are by Google, under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each photo is by its Flickr author,
under [CC BY 2.0]({LICENSE}); `ATTRIBUTION.csv` names the author and original page of every photo.
The photos were resized to at most {MAX_SIDE} px; nothing else was changed.
""")

    zip_path = Path(out_dir) / f"{NAME}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(root.parent))
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    Path(f"{zip_path}.sha256").write_text(f"{digest}  {zip_path.name}\n")
    print(f"Wrote {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB), sha256 {digest}")
    print(f"{len(rows)} photos, {n_train} train; boxes: " +
          ", ".join(f"{n} {box_counts[i]}" for i, n in enumerate(CLASSES.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="build")
    parser.add_argument("--boxes-csv", help="a filtered copy of the train boxes CSV, to skip the 2.3 GB download")
    parser.add_argument("--meta-csv", help="a filtered copy of the train image metadata CSV")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    build(args.out, args.boxes_csv, args.meta_csv, args.seed)
    sys.exit(0)
