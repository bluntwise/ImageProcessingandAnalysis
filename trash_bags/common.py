"""Chemins et constantes partagés par tous les scripts du pipeline."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("TRASH_BAGS_DATA", ROOT / "data"))

OI_DIR = DATA / "openimages"         # photos réelles (Open Images) + manifest.jsonl
GEN_DIR = DATA / "generated"         # images générées + prompts_*.jsonl
AUTO_DIR = DATA / "autolabels"       # boîtes brutes de Grounding DINO, un .json par image
YOLO_DIR = DATA / "yolo"             # dataset final au format YOLO + data.yaml
PREVIEW_DIR = DATA / "preview"       # quelques images annotées pour vérifier les labels
RUNS_DIR = DATA / "runs"             # sorties d'entraînement d'Ultralytics (courbes, poids)

WEIGHTS = ROOT / "weights" / "trash_bags.pt"

CLASS_NAME = "trash_bag"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def list_images(folder):
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def shard(items, index, count):
    """Part `index` (0..count-1) de `items` : sert à répartir le travail entre les GPU."""
    if not 0 <= index < count:
        raise ValueError(f"shard {index} invalide pour {count} parts")
    return items[index::count]
