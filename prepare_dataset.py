"""
Convert the NEU-DET dataset (Pascal VOC XML boxes) into YOLO format and split it
70 / 15 / 15 into train / val / test.

Usage:
    python prepare_dataset.py --src /path/to/NEU-DET --out datasets/neu

It searches --src recursively for *.xml and matches each one to the image with the
same file name, so it works whatever folder layout your download has.
"""
import argparse
import glob
import os
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter

# NEU-DET's 6 classes (names exactly as they appear in the XML files)
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def voc_to_yolo(xml_path: str):
    root = ET.parse(xml_path).getroot()
    w = float(root.find("size/width").text)
    h = float(root.find("size/height").text)
    lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        if name not in CLASSES:
            CLASSES.append(name)
            print(f"  note: new class found -> {name}")
        b = obj.find("bndbox")
        x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"{CLASSES.index(name)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="datasets/neu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    images = {}
    for p in glob.glob(os.path.join(args.src, "**", "*"), recursive=True):
        if p.lower().endswith(IMG_EXTS):
            images[os.path.splitext(os.path.basename(p))[0]] = p
    xmls = sorted(glob.glob(os.path.join(args.src, "**", "*.xml"), recursive=True))
    print(f"Found {len(images)} images and {len(xmls)} XML files")

    pairs = []
    for x in xmls:
        stem = os.path.splitext(os.path.basename(x))[0]
        if stem in images:
            pairs.append((images[stem], x))
    if not pairs:
        raise SystemExit("No image/XML pairs matched - check the --src path.")

    # Stratified split by class (file names look like 'crazing_12')
    by_class = {}
    for img, x in pairs:
        cls = os.path.splitext(os.path.basename(img))[0].rsplit("_", 1)[0]
        by_class.setdefault(cls, []).append((img, x))
    random.seed(args.seed)
    splits = {"train": [], "val": [], "test": []}
    for items in by_class.values():
        random.shuffle(items)
        n = len(items)
        n_tr, n_va = int(0.70 * n), int(0.15 * n)
        splits["train"] += items[:n_tr]
        splits["val"] += items[n_tr:n_tr + n_va]
        splits["test"] += items[n_tr + n_va:]

    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    box_counts = Counter()
    for split, items in splits.items():
        os.makedirs(f"{args.out}/images/{split}", exist_ok=True)
        os.makedirs(f"{args.out}/labels/{split}", exist_ok=True)
        for img, x in items:
            stem = os.path.splitext(os.path.basename(img))[0]
            shutil.copy(img, f"{args.out}/images/{split}/{os.path.basename(img)}")
            lines = voc_to_yolo(x)
            for ln in lines:
                box_counts[CLASSES[int(ln.split()[0])]] += 1
            with open(f"{args.out}/labels/{split}/{stem}.txt", "w") as f:
                f.write("\n".join(lines))
        print(f"{split:5s}: {len(items)} images")

    yaml_path = os.path.join(args.out, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {os.path.abspath(args.out)}\ntrain: images/train\nval: images/val\ntest: images/test\n")
        f.write(f"nc: {len(CLASSES)}\nnames: {CLASSES}\n")
    print("Boxes per class:", dict(box_counts))
    print(f"Wrote {yaml_path}")


if __name__ == "__main__":
    main()
