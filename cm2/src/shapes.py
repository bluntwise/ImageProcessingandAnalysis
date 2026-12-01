# Détection de formes : contours + ShapeDetector
from pathlib import Path

import cv2
import numpy as np

from common.Detector import ShapeDetector

IMG_DIR = Path(__file__).resolve().parent.parent / "img"

# Le poly utilise ../res/shapes_002.jpg : mettre l'image dans cm2/img/ et changer ce nom
SHAPES_IMAGE = IMG_DIR / "image.png"

shape_detector = None


def find_contours(image, canvas):
    color = (255, 10, 10)
    thickness = 3
    contours, hierarchy = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for contour in contours:
        cv2.drawContours(canvas, [contour], -1, color, thickness)
    return contours


def find_shapes(contours, canvas):
    global shape_detector
    contour_color = (255, 10, 10)
    bounding_color = (10, 10, 10)
    text_color = (10, 10, 10)
    for contour in contours:
        shape, area, perimeter, vertices = shape_detector.detect(contour)
        x, y, w, h = shape_detector.get_bounding_rect(contour)
        cx, cy = shape_detector.get_center(contour)

        cv2.drawContours(canvas, [contour], -1, contour_color, 3)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), bounding_color, 1)

        textX = x
        textY = y - 70
        textVert = "Vertices: {:d}".format(vertices)
        textArea = "Area: {:.0f}".format(area)
        textPeri = "Perimeter: {:.0f}".format(perimeter)
        print(shape, textVert, textArea, textPeri)

        cv2.putText(canvas, shape, (textX, textY + 10),
                    cv2.FONT_HERSHEY_COMPLEX, 1, text_color, 2)
        cv2.putText(canvas, textArea, (textX, textY + 40),
                    cv2.FONT_HERSHEY_COMPLEX, 0.8, text_color, 1)
        cv2.putText(canvas, textPeri, (textX, textY + 65),
                    cv2.FONT_HERSHEY_COMPLEX, 0.8, text_color, 1)
        cv2.circle(canvas, (cx, cy), 2, contour_color, 2)


def shape_detection():
    global shape_detector
    # Créer l'objet ShapeDetector
    shape_detector = ShapeDetector()

    # Charger et afficher l'image
    img = cv2.imread(str(SHAPES_IMAGE))
    if img is None:
        raise SystemExit("Impossible de lire " + str(SHAPES_IMAGE))
    cv2.imshow("Original", img)

    # Pré-traitement ; True affiche les étapes intermédiaires
    imgPreprocessed = shape_detector.pre_processing(img, True)

    # Trouver les contours et les dessiner sur une copie de l'image
    imgCanvas = img.copy()
    contours = find_contours(imgPreprocessed, imgCanvas)
    cv2.imshow("Contours", imgCanvas)

    # Reconnaître les formes et les dessiner sur un fond blanc
    imgDetected = np.zeros((img.shape[0], img.shape[1], 3), np.uint8)
    imgDetected[:] = 255, 255, 255
    find_shapes(contours, imgDetected)
    cv2.imshow("Detected", imgDetected)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
