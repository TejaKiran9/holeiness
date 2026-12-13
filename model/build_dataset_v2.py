"""Merge several public pothole datasets into one YOLO detection dataset (v2).

Download each source by hand into data/raw/<name>/ (see DATASETS.md), then:

    python build_dataset_v2.py                 # writes data/v2/ and data/pothole_v2.yaml
    python train.py --data data/pothole_v2.yaml --device 0 --epochs 100

What it does:
- Reads YOLO exports (boxes or polygons) and Pascal VOC (RDD2022).
- Keeps one class, "pothole". Other classes (cracks, manholes, speed breakers...)
  are dropped, so those images become hard negatives (background images).
- Caps negatives to --neg-ratio x the number of pothole images.
- Removes exact and near-exact duplicates (perceptual hash), since several
  Roboflow sets re-upload the same Kaggle images.
- Keeps each source's own train/valid/test split when it has one, so video
  frames from the same clip don't leak between train and val. Otherwise splits
  by a stable hash of the file name.
- Writes data/v2/ATTRIBUTION.md listing every source and licence (CC BY and
  CC BY-SA require attribution; CC BY-SA requires sharing the merged data
  under the same licence if you redistribute it).
"""
import argparse
import csv
import hashlib
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# name: folder under data/raw/. kind: yolo | voc.
# pothole: class names (case-insensitive) that count as a pothole.
# negatives_only: drop every label, use all images as background.
# max: cap on images taken (evenly strided, so long video sets are thinned).
SOURCES = [
    dict(name="bharatpothole", kind="yolo", pothole={"pothole", "potholes", "0"}, max=4000,
         title="BharatPotHole (Mohanty et al., iWatchRoad)", license="CC BY-SA 4.0",
         url="https://www.kaggle.com/datasets/surbhisaswatimohanty/bharatpothole"),
    # Either the full India zip/figshare folder, or the Kaggle D40-only subset (1,530 images).
    dict(name="rdd2022_india", kind="voc", pothole={"d40", "pothole"}, max=None,
         title="RDD2022 India (Arya et al., CRDDC 2022)", license="CC BY 4.0 (figshare) / CC BY-SA 4.0 (GitHub)",
         url="https://doi.org/10.6084/m9.figshare.21431547"),
    dict(name="indian_potholes", kind="yolo", pothole={"pothole", "potholes", "0"}, max=None,
         title="indian-potholes (project-iqlva, Roboflow Universe)", license="CC BY 4.0",
         url="https://universe.roboflow.com/project-iqlva/indian-potholes"),
    dict(name="farzad_seg", kind="yolo", pothole={"pothole", "potholes", "0"}, max=None,
         title="Pothole_Segmentation_YOLOv8 (Farzad Nekouei, Roboflow Universe)", license="CC BY 4.0",
         url="https://github.com/08freyza/Pothole_Segmentation_YOLOv8_Dataset"),
    dict(name="kent_water_dry", kind="yolo", pothole={"pothole", "potholes", "water-filled", "dry",
                                                      "water_filled", "dry_pothole", "wet_pothole"}, max=None,
         title="Annotated Water-Filled and Dry Potholes (Univ. of Kent, Mendeley Data)", license="CC BY 4.0",
         url="https://data.mendeley.com/datasets/tp95cdvgm8/1"),
    dict(name="bangladesh_rdd", kind="yolo", pothole={"pothole", "potholes", "0"}, max=None,
         title="Bangladesh Road Damage Detection Dataset (Mendeley Data)", license="CC BY 4.0",
         url="https://data.mendeley.com/datasets/ktnx66vtmc/1"),
    dict(name="qr4change_no_pothole", kind="plain", subdir="pothole/no", pothole=set(), negatives_only=True,
         max=None, title="Urban Civic Issues: Potholes and Garbage, QR4Change (Mendeley Data), plain-road images",
         license="CC BY 4.0", url="https://data.mendeley.com/datasets/zndzygc3p3/2"),
    dict(name="indian_road_humps", kind="yolo", pothole=set(), negatives_only=True, max=None,
         title="Indian Road Humps (Roboflow Universe)", license="CC BY 4.0",
         url="https://universe.roboflow.com/road-hump/indian-road-humps"),
]


def split_hint(path):
    parts = [p.lower() for p in path.parts]
    for p in reversed(parts):
        if p in ("train", "training"):
            return "train"
        if p in ("valid", "val", "validation"):
            return "val"
        if p == "test":
            return "test"
    return None


def find_names(img_path, root):
    """Class names from the nearest data.yaml at or above the image."""
    d = img_path.parent
    while True:
        for n in ("data.yaml", "data.yml"):
            f = d / n
            if f.exists():
                names = (yaml.safe_load(f.read_text()) or {}).get("names", {})
                return dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
        if d == root or d.parent == d:
            return {}
        d = d.parent


def yolo_items(src, root):
    names_cache = {}
    for img in sorted(root.rglob("*")):
        if img.suffix.lower() not in IMG_EXT or "images" not in img.parts:
            continue
        idx = len(img.parts) - 1 - img.parts[::-1].index("images")
        lbl = Path(*img.parts[:idx], "labels", *img.parts[idx + 1:]).with_suffix(".txt")
        key = img.parent
        if key not in names_cache:
            names_cache[key] = find_names(img, root)
        names = names_cache[key]
        boxes, other = [], Counter()
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                v = line.split()
                if len(v) < 5:
                    continue
                cls = int(float(v[0]))
                name = str(names.get(cls, cls)).lower()
                if name not in src["pothole"]:
                    other[name] += 1
                    continue
                c = list(map(float, v[1:]))
                if len(c) == 4:
                    boxes.append(tuple(c))
                else:  # polygon -> box
                    xs, ys = c[0::2], c[1::2]
                    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
                    boxes.append(((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))
        yield img, boxes, split_hint(img.relative_to(root)), other


def voc_items(src, root):
    imgs = {p.stem: p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT}
    for xml in sorted(root.rglob("*.xml")):
        img = imgs.get(xml.stem)
        if img is None:
            continue
        r = ET.parse(xml).getroot()
        w = float(r.findtext("size/width") or 0)
        h = float(r.findtext("size/height") or 0)
        if not w or not h:
            w, h = Image.open(img).size
        boxes, other = [], Counter()
        for o in r.iter("object"):
            name = (o.findtext("name") or "").strip().lower()
            if name not in src["pothole"]:
                other[name] += 1
                continue
            b = o.find("bndbox")
            x0, y0, x1, y1 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            boxes.append(((x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h))
        # RDD2022 test sets have no labels, so only labelled images are used; split ourselves.
        yield img, boxes, None, other


def plain_items(src, root):
    """Unlabelled images (e.g. a classification set's "no pothole" folder), used as negatives."""
    sub = src.get("subdir", "").lower()
    for img in sorted(root.rglob("*")):
        if img.suffix.lower() in IMG_EXT and sub in img.relative_to(root).as_posix().lower():
            yield img, [], None, Counter()


def ahash(path):
    im = Image.open(path).convert("L").resize((8, 8), Image.BILINEAR)
    px = list(im.tobytes())
    m = sum(px) / 64
    return sum(1 << i for i, p in enumerate(px) if p > m)


def stride(items, n):
    if n is None or len(items) <= n:
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--out", default="data/v2")
    p.add_argument("--neg-ratio", type=float, default=0.3, help="max negatives per pothole image")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--min-box", type=float, default=0.004, help="drop boxes thinner than this (normalized)")
    args = p.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    if out.exists():
        shutil.rmtree(out)

    pos, neg, used = [], [], []
    for src in SOURCES:
        root = raw / src["name"]
        if not root.exists():
            print(f"skip {src['name']}: {root} not found")
            continue
        reader = {"voc": voc_items, "yolo": yolo_items, "plain": plain_items}[src["kind"]]
        items = list(reader(src, root))
        dropped = Counter()
        for *_, other in items:
            dropped.update(other)
        clean = []
        for img, boxes, hint, _ in items:
            boxes = [] if src.get("negatives_only") else [b for b in boxes if b[2] > args.min_box and b[3] > args.min_box]
            clean.append((src, img, boxes, hint))
        sp = stride([c for c in clean if c[2]], src["max"])
        sn = [c for c in clean if not c[2]]
        pos += sp
        neg += sn
        used.append(src)
        print(f"{src['name']}: {len(sp)} pothole images, {len(sn)} candidate negatives"
              + (f" (dropped labels: {dict(dropped)})" if dropped else ""))

    # Negatives: evenly sampled across sources up to the cap.
    cap = int(len(pos) * args.neg_ratio)
    by_src = defaultdict(list)
    for c in neg:
        by_src[c[0]["name"]].append(c)
    chosen, i = [], 0
    while len(chosen) < cap and any(by_src.values()):
        for k in list(by_src):
            if by_src[k] and len(chosen) < cap:
                chosen.append(by_src[k].pop(0 if i % 2 == 0 else -1))
        i += 1

    seen, rows, stats = set(), [], Counter()
    for src, img, boxes, hint in pos + chosen:
        try:
            h = ahash(img)
        except Exception as e:  # corrupt image
            print(f"bad image {img}: {e}")
            continue
        if h in seen:
            stats["duplicates"] += 1
            continue
        seen.add(h)
        split = hint or ("val" if int(hashlib.md5(img.name.encode()).hexdigest(), 16) % 1000 < args.val_frac * 1000 else "train")
        name = f"{src['name']}__{img.stem}"
        di, dl = out / split / "images", out / split / "labels"
        di.mkdir(parents=True, exist_ok=True)
        dl.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, di / (name + img.suffix.lower()))
        (dl / (name + ".txt")).write_text("".join(f"0 {x:.6f} {y:.6f} {w:.6f} {hh:.6f}\n" for x, y, w, hh in boxes))
        stats[(src["name"], split, "pos" if boxes else "neg")] += 1
        rows.append((name, src["name"], split, len(boxes)))

    with open(out / "manifest.csv", "w", newline="") as f:
        csv.writer(f).writerows([("file", "source", "split", "boxes")] + rows)
    att = ["# Attribution\n", "This merged dataset is built from the sources below. "
           "Because some are CC BY-SA 4.0, redistribute the merged images and labels only under CC BY-SA 4.0.\n"]
    att += [f"- {s['title']}, {s['license']}: {s['url']}" for s in used]
    (out / "ATTRIBUTION.md").write_text("\n".join(att) + "\n")

    splits = sorted({k[1] for k in stats if isinstance(k, tuple)})
    val = "val" if "val" in splits else "train"
    ycfg = Path(args.out).resolve().parent / "pothole_v2.yaml"
    lines = [f"path: {out.resolve()}", "train: train/images", f"val: {val}/images"]
    if "test" in splits:
        lines.append("test: test/images")
    ycfg.write_text("\n".join(lines + ["names:", "  0: pothole"]) + "\n")

    print("\nper source / split (pothole images + negatives):")
    for s in used:
        print("  " + s["name"] + ": " + ", ".join(
            f"{sp} {stats[(s['name'], sp, 'pos')]}+{stats[(s['name'], sp, 'neg')]}" for sp in splits))
    print(f"duplicates removed: {stats['duplicates']}")
    print(f"total images: {len(rows)}  ->  {ycfg}")


if __name__ == "__main__":
    main()
