# - Zweck: Das Skript baut aus einem COCO-Datensatz (JSON + Bilder) einen fertigen YOLO-Trainingsdatensatz.

# - Was es einliest:
#   - COCO-Annotationen aus der Datei COCO_JSON.
#   - Bilder aus dem Ordner IMAGES_ROOT.
#   - Zielordner ist OUT_ROOT.

# - Hauptschritte:
#   1) COCO laden und Klassenliste bauen:
#      - Ordnet die COCO-Kategorien auf 0,1,2,... um und sammelt die Klassennamen.
#   2) Annotationen in YOLO-Format umrechnen:
#      - Für jedes Bild wird eine .txt-Datei erstellt.
#      - COCO-Bounding-Boxen [x, y, w, h] (Pixel) werden in YOLO-Format umgewandelt:
#        class cx cy w h (alles relativ 0–1 normalisiert).
#   3) Bilder finden:
#      - Sucht Bilder im Bilder-Ordner, auch wenn Dateinamen von Roboflow umbenannt wurden (z.B. mit “.rf.” im Namen).
#   4) Train/Val-Split:
#      - Teilt die Bilder zufällig in Train und Val (VAL_RATIO, SEED).
#      - Kopiert (oder verlinkt, je nach LINK) die Bilder und die passenden Label-Dateien in:
#        - images/train, images/val
#        - labels/train, labels/val
#      - Fehlende Bilder werden gemeldet und übersprungen.
#   5) data.yaml schreiben:
#      - Erstellt eine data.yaml mit Pfaden und den Klassennamen für YOLO.

# - Ausgabe/Protokoll:
#   - Zeigt Anzahl Klassen, Boxen, Train-/Val-Bilder, fehlende Bilder.
#   - Gibt einen Beispiel-Trainingsbefehl für YOLO aus.

# - Konfiguration oben im Skript:
#   - COCO_JSON, IMAGES_ROOT, OUT_ROOT, VAL_RATIO, SEED, LINK (copy/hardlink/symlink).

#!/usr/bin/env python3
"""
coco2yolo.py — Convert a COCO annotations JSON into a ready-to-train YOLO dataset.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import json
import random
import shutil
import sys
import os
from typing import Dict, List, Tuple, Optional

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Hardcoded config (anpassen)
COCO_JSON   = Path(r"c:\\Users\\adria\Documents\\FishingBot\\_annotations.coco.json")
IMAGES_ROOT = Path(r"c:\\Users\\adria\Documents\\FishingBot\\images")
OUT_ROOT    = Path(r"c:\\Users\\adria\Documents\\FishingBot\\dataset_yolo")
VAL_RATIO   = 0.2
SEED        = 42
LINK        = None  # None | "hard" | "symlink"

def warn(*args):
    print("[WARN]", *args, file=sys.stderr)

def info(*args):
    print("[INFO]", *args, file=sys.stdout)

def clip01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)

def load_coco(json_path: Path) -> Dict:
    with json_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)
    required = ["images", "annotations", "categories"]
    for k in required:
        if k not in coco:
            raise ValueError(f"COCO JSON missing key: '{k}'")
    return coco

def build_class_mapping(categories: List[Dict]) -> Tuple[Dict[int,int], List[str]]:
    # map original category IDs -> contiguous 0..N-1 in order of original id
    sorted_cats = sorted(categories, key=lambda c: c["id"])
    names = [c["name"] for c in sorted_cats]
    cat_to_idx = {c["id"]: i for i, c in enumerate(sorted_cats)}
    return cat_to_idx, names

def index_images(images: List[Dict]) -> Dict[int, Dict]:
    return {im["id"]: im for im in images}

def scan_images_root(images_root: Path) -> Dict[str, Path]:
    """
    Recursively scans images_root and returns mapping basename(lower) -> full path.
    If basenames are duplicated, later ones overwrite (we also try exact relative path first).
    """
    mapping = {}
    for p in images_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            mapping[p.name.lower()] = p
    return mapping

def rf_base_candidates(file_name: str) -> List[str]:
    """
    Build candidate basenames for Roboflow-style filenames:
    'name_ext.rf.<hash>.<ext>' -> try also 'name.<ext>'.
    """
    name = Path(file_name).name.lower()
    cands = [name]
    for ext in ("jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"):
        token = f"_{ext}.rf."
        if token in name:
            prefix = name.split(token)[0]
            cands.append(f"{prefix}.{ext}")
    # de-duplicate while preserving order
    seen = set()
    out = []
    for n in cands:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out

def locate_image_file(images_root: Path, im_entry: Dict, scanned: Dict[str, Path]) -> Optional[Path]:
    """
    Try to locate actual image file for a COCO image entry.
    1) Prefer images_root / file_name if exists (supports nested paths in file_name).
    2) Fallback: search by basename in scanned index (including RF fallback candidates).
    """
    file_name = im_entry.get("file_name") or ""
    cand1 = (images_root / file_name).resolve()
    if cand1.exists():
        return cand1

    # Try fallback candidates (Roboflow hashed and stripped variants)
    for base in rf_base_candidates(file_name):
        p = scanned.get(base)
        if p and p.exists():
            return p

    return None

def convert_annots_to_yolo(
    coco: Dict,
    images_root: Path,
    out_labels_tmp: Path,
) -> Tuple[Dict[int, Path], int, List[str], Dict[int, Dict]]:
    """
    Write a temporary labels .txt for each image id (by image 'file_name' stem).
    Returns:
        imgid_to_lblpath: mapping image_id -> temp label path
        total_boxes: int
        class_names: list of class names
        images_by_id: dict of image entries
    """
    cat_to_idx, class_names = build_class_mapping(coco["categories"])
    images_by_id = index_images(coco["images"])

    out_labels_tmp.mkdir(parents=True, exist_ok=True)

    # Start with empty labels for every image
    imgid_to_lblpath: Dict[int, Path] = {}
    for img_id, im in images_by_id.items():
        base = Path(im["file_name"]).stem
        imgid_to_lblpath[img_id] = out_labels_tmp / f"{base}.txt"
        imgid_to_lblpath[img_id].write_text("", encoding="utf-8")

    # Fill annotations
    agg: Dict[int, List[str]] = {img_id: [] for img_id in images_by_id.keys()}
    total_boxes = 0
    for ann in coco["annotations"]:
        img_id = ann["image_id"]
        if img_id not in images_by_id:
            warn(f"Annotation refers to unknown image id {img_id}, skipping")
            continue
        im = images_by_id[img_id]
        W = float(im.get("width", 0))
        H = float(im.get("height", 0))
        if W <= 0 or H <= 0:
            warn(f"Image id {img_id} has non-positive width/height in COCO, skipping its annots")
            continue
        bbox = ann.get("bbox")
        if not bbox or len(bbox) != 4:
            continue

        x, y, w, h = map(float, bbox)
        cx = (x + w / 2.0) / W
        cy = (y + h / 2.0) / H
        nw = w / W
        nh = h / H
        cx, cy, nw, nh = map(clip01, (cx, cy, nw, nh))

        cls = cat_to_idx.get(ann["category_id"])
        if cls is None:
            warn(f"Unknown category id {ann['category_id']} in annotation, skipping")
            continue

        agg[img_id].append(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        total_boxes += 1

    # Write files
    for img_id, lines in agg.items():
        p = imgid_to_lblpath[img_id]
        p.write_text("\n".join(lines), encoding="utf-8")

    return imgid_to_lblpath, total_boxes, class_names, images_by_id

def make_split(
    images_by_id: Dict[int, Dict],
    images_root: Path,
    imgid_to_lblpath: Dict[int, Path],
    out_root: Path,
    val_ratio: float,
    seed: int = 42,
    link: Optional[str] = None  # None|hard|symlink, default None means copy
) -> Tuple[int, int, int]:
    """
    Split images + labels into train/val under out_root.
    Returns (num_train, num_val, num_missing_images)
    """
    rng = random.Random(seed)
    out_imgs_train = out_root / "images" / "train"
    out_imgs_val   = out_root / "images" / "val"
    out_lbls_train = out_root / "labels" / "train"
    out_lbls_val   = out_root / "labels" / "val"
    for d in [out_imgs_train, out_imgs_val, out_lbls_train, out_lbls_val]:
        d.mkdir(parents=True, exist_ok=True)

    scanned = scan_images_root(images_root)

    img_ids = list(images_by_id.keys())
    rng.shuffle(img_ids)
    val_count = int(round(len(img_ids) * val_ratio))
    val_set = set(img_ids[:val_count])

    n_train = n_val = n_missing = 0

    def place(src: Path, dst: Path):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if link == "hard":
            try:
                if dst.exists():
                    dst.unlink()
                os.link(src, dst)
            except Exception:
                shutil.copy2(src, dst)
        elif link == "symlink":
            try:
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                os.symlink(src, dst)
            except Exception:
                shutil.copy2(src, dst)
        else:
            shutil.copy2(src, dst)

    for img_id, im in images_by_id.items():
        split = "val" if img_id in val_set else "train"
        img_path = locate_image_file(images_root, im, scanned)
        if not img_path or not img_path.exists():
            n_missing += 1
            warn(f"Image file not found for '{im.get('file_name')}', skipping copy (label will also be skipped).")
            continue

        base = img_path.name  # keep original file name
        if split == "val":
            place(img_path, out_imgs_val / base)
            lbl_src = imgid_to_lblpath[img_id]
            place(lbl_src, out_lbls_val / (Path(base).with_suffix(".txt").name))
            n_val += 1
        else:
            place(img_path, out_imgs_train / base)
            lbl_src = imgid_to_lblpath[img_id]
            place(lbl_src, out_lbls_train / (Path(base).with_suffix(".txt").name))
            n_train += 1

    return n_train, n_val, n_missing

def write_data_yaml(out_root: Path, class_names: List[str]) -> Path:
    yaml_text = "path: {}\ntrain: images/train\nval: images/val\nnames: {}\n".format(
        str(out_root.resolve()).replace("\\", "/"),
        class_names
    )
    p = out_root / "data.yaml"
    p.write_text(yaml_text, encoding="utf-8")
    return p

def main():
    coco_path   = COCO_JSON
    images_root = IMAGES_ROOT
    out_root    = OUT_ROOT
    val_ratio   = VAL_RATIO
    seed        = SEED
    link        = LINK

    if not coco_path.exists():
        raise SystemExit(f"COCO json not found: {coco_path}")
    if not images_root.exists():
        raise SystemExit(f"Images root not found: {images_root}")
    out_root.mkdir(parents=True, exist_ok=True)

    info("Loading COCO:", coco_path)
    coco = load_coco(coco_path)

    tmp_labels = out_root / ".tmp_labels"
    info("Converting annotations to YOLO labels...")
    imgid_to_lblpath, total_boxes, class_names, images_by_id = convert_annots_to_yolo(
        coco, images_root, tmp_labels
    )

    info("Creating train/val split and placing files...")
    n_train, n_val, n_missing = make_split(
        images_by_id, images_root, imgid_to_lblpath, out_root, val_ratio, seed, link
    )

    info("Writing data.yaml...")
    yaml_path = write_data_yaml(out_root, class_names)

    # Cleanup temp labels
    try:
        shutil.rmtree(tmp_labels)
    except Exception:
        pass

    info("Done.")
    info(f"Classes: {class_names}")
    info(f"Total boxes: {total_boxes}")
    info(f"Train images: {n_train}  |  Val images: {n_val}  |  Missing image files: {n_missing}")
    info(f"Dataset root: {out_root.resolve()}")
    info(f"data.yaml: {yaml_path.resolve()}")
    info("You can now train with e.g.:")
    info(f"  yolo detect train data={yaml_path.resolve()} model=yolov8n.pt imgsz=640 epochs=100 batch=16")

if __name__ == "__main__":
    main()
