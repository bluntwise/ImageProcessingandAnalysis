"""Étape 5 : entraîne YOLO (Ultralytics) sur le dataset construit par build_dataset.py.

On part d'un modèle pré-entraîné sur COCO (il sait déjà « voir ») et on l'affine sur une
seule classe, trash_bag. Avec deux GPU : --device 0,1 (entraînement distribué, DDP).

    python train.py --device 0,1                   # yolo26s, 150 époques
    python train.py --model yolo26m.pt --device 0,1 --batch 128

Courbes et résultats dans data/runs/ ; le meilleur modèle est copié dans
weights/trash_bags.pt (à récupérer pour detect.py).
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

from common import RUNS_DIR, WEIGHTS, YOLO_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="yolo26s.pt", help="n/s/m/l/x : du plus rapide au plus précis")
    parser.add_argument("--data", default=str(YOLO_DIR / "data.yaml"))
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=64, help="taille de batch totale, répartie sur les GPU")
    parser.add_argument("--device", default="0", help="'0', '0,1', 'cpu' ou 'mps'")
    parser.add_argument("--workers", type=int, default=8, help="processus de chargement par GPU")
    parser.add_argument("--cache", default="ram", choices=["ram", "disk", "none"],
                        help="ram : rapide mais ~15 Go de RAM ; disk : peu de RAM")
    parser.add_argument("--patience", type=int, default=30, help="arrêt si pas de progrès pendant N époques")
    parser.add_argument("--name", default="trash_bags")
    parser.add_argument("--out", default=str(WEIGHTS), help="où copier le meilleur modèle")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, workers=args.workers, patience=args.patience,
                project=str(RUNS_DIR), name=args.name, exist_ok=True,
                cache=False if args.cache == "none" else args.cache, cos_lr=True, close_mosaic=15)

    best = RUNS_DIR / args.name / "weights" / "best.pt"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, out)
    print(f"Meilleur modèle : {out}")

    metrics = YOLO(out).val(data=args.data, imgsz=args.imgsz, device=args.device.split(",")[0])
    print(f"Validation : mAP50 = {metrics.box.map50:.3f}  mAP50-95 = {metrics.box.map:.3f}")


if __name__ == "__main__":
    main()
