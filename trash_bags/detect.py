"""Détection de sacs poubelles avec le modèle entraîné (weights/trash_bags.pt).

Même interface que detector/human_detector.py : une image, une vidéo ou la webcam.
Marche sur un Mac (CPU ou GPU Apple), pas besoin de carte NVIDIA pour détecter.

    python detect.py photo.jpg                 # affiche et enregistre photo_bags.jpg
    python detect.py video.mp4                 # Échap pour quitter
    python detect.py 0                         # webcam
    python detect.py photo.jpg --conf 0.5      # moins de fausses détections
"""

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from common import IMG_EXTS, WEIGHTS


def detect_bags(model, image, conf):
    """Renvoie [(x, y, w, h, score), ...] triées par score."""
    result = model.predict(image, conf=conf, verbose=False)[0]
    dets = [(int(x1), int(y1), int(x2 - x1), int(y2 - y1), float(s))
            for (x1, y1, x2, y2), s in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())]
    return sorted(dets, key=lambda d: d[4], reverse=True)


def draw(image, detections):
    out = image.copy()
    for i, (x, y, w, h, score) in enumerate(detections, start=1):
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(out, f"trash_bag-{i} {score:.2f}", (x, max(12, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="image, vidéo, ou index de webcam (0)")
    parser.add_argument("--weights", default=str(WEIGHTS))
    parser.add_argument("--conf", type=float, default=0.35, help="score minimal")
    parser.add_argument("--no-show", action="store_true", help="ne pas ouvrir de fenêtre")
    args = parser.parse_args()

    if not Path(args.weights).exists():
        raise SystemExit(f"Modèle introuvable : {args.weights} (lancer train.py, ou le copier depuis la machine GPU)")
    model = YOLO(args.weights)
    src = args.source

    if Path(src).suffix.lower() in IMG_EXTS:
        img = cv2.imread(src)
        if img is None:
            raise SystemExit(f"Image introuvable : {src}")
        t0 = time.perf_counter()
        dets = detect_bags(model, img, args.conf)
        print(f"{len(dets)} sac(s) en {(time.perf_counter() - t0) * 1000:.0f} ms")
        out = draw(img, dets)
        out_path = Path(src).with_name(f"{Path(src).stem}_bags{Path(src).suffix}")
        cv2.imwrite(str(out_path), out)
        print(f"Résultat : {out_path}")
        if not args.no_show:
            cv2.imshow("Trash bags", out)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir : {src}")
    fps, t_prev = 0.0, time.perf_counter()
    success, frame = cap.read()
    while success:
        out = draw(frame, detect_bags(model, frame, args.conf))
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        cv2.putText(out, f"{fps:.0f} FPS", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("Trash bags", out)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        success, frame = cap.read()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
