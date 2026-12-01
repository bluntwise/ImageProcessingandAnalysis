from pathlib import Path

import cv2
import numpy as np

from common.Detector import ColorDetector

# Dossier imgs/ résolu depuis ce fichier : le script marche quel que soit le dossier de lancement
IMG_DIR = Path(__file__).resolve().parent / "imgs"


def color_mask(hsv, detector, label):
    """Masque des pixels dont la couleur HSV est dans la plage `label` du détecteur."""
    lower, upper = detector.colors[label]
    return cv2.inRange(hsv, np.array(lower), np.array(upper))


img = cv2.imread(str(IMG_DIR / "flower.png"))
if img is None:
    raise SystemExit(f"Image introuvable : {IMG_DIR / 'gta6.png'}")
imgHSV = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

detector = ColorDetector()

# Le rouge est à cheval sur H = 0 et H = 179 : on réunit les deux plages
mask1 = color_mask(imgHSV, detector, "Red_2")
mask2 = color_mask(imgHSV, detector, "Red_1")
mask = cv2.bitwise_or(mask1, mask2)

result = cv2.bitwise_and(img, img, mask=mask)

# Couleur moyenne de chaque plage, séparément : sur le masque réuni, la moyenne
# de H mélangerait ~5 et ~172 et tomberait vers 60 (vert)
labels = []
for m in (mask1, mask2):
    label, mean = detector.get_color_label(imgHSV, m)
    pixels = cv2.countNonZero(m)
    print(f"{label} : {pixels} pixels, HSV moyen = ({mean[0]:.0f}, {mean[1]:.0f}, {mean[2]:.0f})")
    labels.append((pixels, label))

# On affiche le nom de la plage qui a le plus de pixels
label = max(labels)[1]
cv2.putText(result, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

cv2.imwrite(str(IMG_DIR / "mask.png"), mask)
cv2.imwrite(str(IMG_DIR / "result.png"), result)

# Détection des formes colorées : un contour par forme, étiqueté par sa couleur moyenne
shapes = cv2.imread(str(IMG_DIR / "shapes_002.jpg"))
if shapes is None:
    raise SystemExit(f"Image introuvable : {IMG_DIR / 'shapes_002.jpg'}")
shapesHSV = cv2.cvtColor(shapes, cv2.COLOR_BGR2HSV)
colors_mask = cv2.inRange(shapesHSV, (0, 90, 100), (179, 255, 255))
contours_img = shapes.copy()
for contour, label, mean in detector.detect(colors_mask, shapesHSV):
    if cv2.contourArea(contour) < 100:
        continue
    cv2.drawContours(contours_img, [contour], -1, (0, 255, 0), 2)
    x, y, w, h = cv2.boundingRect(contour)
    cv2.putText(contours_img, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    print(label, [round(v) for v in mean])

cv2.imwrite(str(IMG_DIR / "contours.png"), contours_img)

cv2.imshow('Original', img)
cv2.imshow('Masque', mask)
cv2.imshow('Resultat', result)
cv2.imshow('Contours', contours_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
