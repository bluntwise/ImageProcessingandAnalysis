"""Étape 4 : filtre les annotations de Grounding DINO et construit le dataset YOLO.

Règles de tri :
- seules les boîtes étiquetées « plastic bag » comptent ; une boîte de sac qui recouvre
  presque une boîte de poubelle est jetée (c'est la poubelle qui a été vue) ;
- une boîte est gardée si son score >= --min-score, si elle n'est pas minuscule et ne
  couvre pas toute l'image (erreur classique de Grounding DINO) ; doublons fusionnés (NMS) ;
- image générée « avec sacs » où rien n'est trouvé : la génération a raté, on la jette ;
- image générée « sans sac » où un sac est trouvé : ambiguë, on la jette ;
- photo Open Images sans sac détecté : gardée comme exemple négatif.

Validation = photos réelles des splits validation/test d'Open Images (mesurent surtout
les fausses détections sur des poubelles) + 10 % des images générées.

    python build_dataset.py                    # data/yolo/ + data/preview/
    python build_dataset.py --min-score 0.4    # plus strict, sans relancer autolabel
"""

import argparse
import json
import os
import random
import shutil
import zlib

from PIL import Image, ImageDraw

from common import AUTO_DIR, CLASS_NAME, GEN_DIR, OI_DIR, PREVIEW_DIR, YOLO_DIR


def nms(boxes, iou_threshold):
    """boxes : [[x1, y1, x2, y2, score], ...] -> boîtes gardées, par score décroissant."""
    boxes = sorted(boxes, key=lambda b: b[4], reverse=True)
    kept = []
    for b in boxes:
        if all(iou(b, k) < iou_threshold for k in kept):
            kept.append(b)
    return kept


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


POSITIVE = "plastic bag"


def bag_boxes(entry):
    """Boîtes étiquetées sac. Les étiquettes fusionnées (« plastic bag dumpster ») sont ambiguës : ignorées."""
    return [b[:5] for b in entry["boxes"] if b[5].strip() == POSITIVE]


def clean_boxes(entry, args):
    w, h = entry["width"], entry["height"]
    containers = [b[:5] for b in entry["boxes"] if b[5].strip() != POSITIVE and b[4] >= args.min_score]
    good = []
    for x1, y1, x2, y2, s in bag_boxes(entry):
        x1, x2 = max(0.0, x1), min(float(w), x2)
        y1, y2 = max(0.0, y1), min(float(h), y2)
        bw, bh = x2 - x1, y2 - y1
        if s < args.min_score or bw < 8 or bh < 8:
            continue
        if bw * bh > args.max_area * w * h:
            continue
        if any(iou([x1, y1, x2, y2], c) > args.container_iou for c in containers):
            continue
        good.append([x1, y1, x2, y2, s])
    return nms(good, args.nms)


def load_sources():
    """{nom de fichier: (dossier, origine, split d'origine, négatif voulu)}"""
    sources = {}
    manifest = OI_DIR / "manifest.jsonl"
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            e = json.loads(line)
            sources[e["file"]] = (OI_DIR / "images", "openimages", e["split"], None)
    for prompts in sorted(GEN_DIR.glob("prompts_*.jsonl")):
        for line in prompts.read_text().splitlines():
            e = json.loads(line)
            sources[e["file"]] = (GEN_DIR / "images", "generated", None, e["negative"])
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-score", type=float, default=0.35, help="score Grounding DINO minimal")
    parser.add_argument("--neg-reject", type=float, default=0.3,
                        help="image générée sans sac jetée si une boîte dépasse ce score")
    parser.add_argument("--max-area", type=float, default=0.95, help="part max de l'image couverte par une boîte")
    parser.add_argument("--nms", type=float, default=0.5)
    parser.add_argument("--container-iou", type=float, default=0.6,
                        help="sac jeté s'il recouvre une poubelle au-delà de ce recouvrement")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="part des images générées en validation")
    parser.add_argument("--previews", type=int, default=60)
    args = parser.parse_args()

    sources = load_sources()
    if YOLO_DIR.exists():
        shutil.rmtree(YOLO_DIR)
    for split in ("train", "val"):
        (YOLO_DIR / "images" / split).mkdir(parents=True)
        (YOLO_DIR / "labels" / split).mkdir(parents=True)

    stats = {k: 0 for k in ("train", "val", "boxes", "negatives", "gen_failed", "gen_ambiguous", "unknown")}
    kept = []
    for path in sorted(AUTO_DIR.glob("*.json")):
        entry = json.loads(path.read_text())
        if entry["file"] not in sources:
            stats["unknown"] += 1
            continue
        folder, origin, oi_split, negative = sources[entry["file"]]
        boxes = clean_boxes(entry, args)

        if origin == "generated":
            if negative:
                if any(b[4] >= args.neg_reject for b in bag_boxes(entry)):
                    stats["gen_ambiguous"] += 1
                    continue
                boxes = []
            elif not boxes:
                stats["gen_failed"] += 1
                continue
            is_val = zlib.crc32(entry["file"].encode()) % 10_000 < args.val_fraction * 10_000
        else:
            is_val = oi_split in ("validation", "test")

        split = "val" if is_val else "train"
        w, h = entry["width"], entry["height"]
        lines = [f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                 for x1, y1, x2, y2, _ in boxes]
        stem = os.path.splitext(entry["file"])[0]
        os.symlink(folder / entry["file"], YOLO_DIR / "images" / split / entry["file"])
        (YOLO_DIR / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

        stats[split] += 1
        stats["boxes"] += len(boxes)
        stats["negatives"] += not boxes
        kept.append((folder / entry["file"], boxes))

    (YOLO_DIR / "data.yaml").write_text(
        f"path: {YOLO_DIR}\ntrain: images/train\nval: images/val\nnames:\n  0: {CLASS_NAME}\n")

    # Aperçu : quelques images avec leurs boîtes, à regarder avant d'entraîner
    if PREVIEW_DIR.exists():
        shutil.rmtree(PREVIEW_DIR)
    PREVIEW_DIR.mkdir(parents=True)
    for img_path, boxes in random.Random(0).sample(kept, min(args.previews, len(kept))):
        img = Image.open(img_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        for x1, y1, x2, y2, s in boxes:
            draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=3)
            draw.text((x1 + 4, y1 + 4), f"{s:.2f}", fill=(0, 255, 0))
        img.save(PREVIEW_DIR / img_path.name)

    print(json.dumps(stats, indent=2))
    print(f"Dataset : {YOLO_DIR / 'data.yaml'}  |  aperçu des labels : {PREVIEW_DIR}")
    if stats["val"] == 0 or stats["boxes"] == 0:
        raise SystemExit("Dataset inutilisable : aucune image de validation ou aucune boîte")


if __name__ == "__main__":
    main()
