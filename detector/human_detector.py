"""Détection d'humains HOG + SVM : même principe que simple_detector.py, en plus rapide et plus propre.

Même détecteur (HOGDescriptor + getDefaultPeopleDetector + detectMultiScale), avec :
1. Niveaux de gris : le gradient est calculé sur 1 canal au lieu de 3.
2. Image réduite à PROC_WIDTH px de large avant la détection (le modèle cherche des
   fenêtres de 64x128 : une image HD fait surtout parcourir des échelles inutiles),
   puis boîtes ramenées à la taille d'origine.
3. Padding autour de l'image : détecte aussi les personnes coupées par le bord.
4. Seuil sur le score SVM + suppression des non-maxima (NMS) : une seule boîte par
   personne au lieu de plusieurs boîtes superposées.
5. Vidéo : détection une image sur DETECT_EVERY, les boîtes sont conservées entre deux.

Lancement (depuis la racine du dépôt) :
    .venv/bin/python detector/human_detector.py                  # image de test puis webcam
    .venv/bin/python detector/human_detector.py photo.jpg        # une image
    .venv/bin/python detector/human_detector.py video.mp4        # une vidéo (Échap pour quitter)
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

IMG_DIR = Path(__file__).resolve().parent / "imgs"

PROC_WIDTH = 480        # largeur de travail ; plus petit = plus rapide mais rate les personnes lointaines
WIN_STRIDE = (8, 8)     # pas de la fenêtre glissante (comme dans le CM)
PADDING = (8, 8)        # marge ajoutée autour de l'image
SCALE = 1.05            # pas de la pyramide d'échelles ; 1.1 est ~2x plus rapide, moins précis
MIN_SCORE = 0.5         # score SVM minimal pour garder une détection
NMS_THRESHOLD = 0.3     # recouvrement (IoU) au-delà duquel deux boîtes sont fusionnées
DETECT_EVERY = 2        # vidéo : détection une image sur N

hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())


def detect_humans(image):
    """Renvoie [(x, y, w, h, score), ...] dans les coordonnées de `image`, triées par score."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    f = min(1.0, PROC_WIDTH / gray.shape[1])  # on ne réduit que si l'image est plus large
    if f < 1.0:
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)

    boxes, scores = hog.detectMultiScale(gray, winStride=WIN_STRIDE, padding=PADDING, scale=SCALE)
    if len(boxes) == 0:
        return []

    boxes = [[int(round(v / f)) for v in box] for box in boxes]
    scores = np.ravel(scores).astype(float).tolist()
    keep = np.ravel(cv2.dnn.NMSBoxes(boxes, scores, MIN_SCORE, NMS_THRESHOLD))
    return sorted(((*boxes[i], scores[i]) for i in keep), key=lambda d: d[4], reverse=True)


def draw(image, detections):
    """Encadre chaque détection : person-1, person-2... (sans modifier l'image d'entrée)."""
    out = image.copy()
    for person, (x, y, w, h, score) in enumerate(detections, start=1):
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(out, f"person-{person} {score:.2f}", (x, max(12, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return out


def human_detection(image):
    return draw(image, detect_humans(image))


def human_detection_from_video(source=0):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir : {source}")
    detections, frame_id, fps, t_prev = [], 0, 0.0, time.perf_counter()
    success, image = cap.read()
    while success:
        if frame_id % DETECT_EVERY == 0:
            detections = detect_humans(image)
        frame_id += 1

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)  # moyenne glissante
        t_prev = now
        out = draw(image, detections)
        cv2.putText(out, f"{fps:.0f} FPS", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("Human Detection from Video", out)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        success, image = cap.read()
    cap.release()
    cv2.destroyAllWindows()


def show_image(path):
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"Image introuvable : {path}")
    t0 = time.perf_counter()
    detections = detect_humans(img)
    print(f"{len(detections)} personne(s) en {(time.perf_counter() - t0) * 1000:.1f} ms")
    cv2.imshow("Human Detection", draw(img, detections))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        src = sys.argv[1]
        if Path(src).suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}:
            show_image(src)
        else:
            human_detection_from_video(int(src) if src.isdigit() else src)
    else:
        show_image(IMG_DIR / "basketball.png")
        print("Loading webcam video...")
        human_detection_from_video()
