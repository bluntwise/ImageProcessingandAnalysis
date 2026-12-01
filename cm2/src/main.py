# Nouveau poly de CM : Morphological Image Processing
from pathlib import Path

import cv2
import numpy as np

from shapes import shape_detection

# Images du poly : cm2/img/
IMG_DIR = Path(__file__).resolve().parent.parent / "img"

# Le poly utilise ./res/flower001.jpg : mettre l'image dans cm2/img/ et changer ce nom
IMAGE = IMG_DIR / "william.jpg"


def nothing(x):
    pass


def canny_edge_detection():
    lower, upper = 100, 200
    image = cv2.imread(str(IMAGE))
    if image is None:
        raise SystemExit("Impossible de lire " + str(IMAGE))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    cv2.namedWindow("Canny")
    cv2.createTrackbar("Lower", "Canny", lower, 500, nothing)
    cv2.createTrackbar("Upper", "Canny", upper, 500, nothing)
    cv2.imshow("Original", image)
    cv2.imshow("Gray", gray)

    while True:
        lower = cv2.getTrackbarPos("Lower", "Canny")
        upper = cv2.getTrackbarPos("Upper", "Canny")
        canny = cv2.Canny(gray, lower, upper)
        cv2.imshow("Canny", canny)
        ch = cv2.waitKey(10)
        # Appuyer sur 'ESC' pour quitter
        if (ch & 0xFF) == 27:
            break
        # Appuyer sur 's' pour enregistrer
        elif ch == ord("s"):
            filepath = IMG_DIR / "canny.png"
            cv2.imwrite(str(filepath), canny)
            print("Fichier enregistré : " + str(filepath))
    cv2.destroyAllWindows()


# --- Morphologie : dilatation et érosion ---

def wait_and_save(image, filename):
    """Attend ESC pour continuer ; 's' enregistre image dans img/filename."""
    while True:
        ch = cv2.waitKey(10)
        # Appuyer sur 'ESC' pour quitter
        if (ch & 0xFF) == 27:
            break
        # Appuyer sur 's' pour enregistrer
        elif ch == ord("s"):
            filepath = IMG_DIR / filename
            cv2.imwrite(str(filepath), image)
            print("Fichier enregistré : " + str(filepath))
    cv2.destroyAllWindows()


def dilation(image, ksize=(1, 1)):
    kernel = np.ones(ksize, np.uint8)
    dilated = cv2.dilate(image, kernel, iterations=1)
    cv2.imshow("Original", image)
    cv2.imshow("Dilation", dilated)
    wait_and_save(dilated, "dilation.png")
    return dilated


def erosion(image, ksize=(1, 1)):
    kernel = np.ones(ksize, np.uint8)
    eroded = cv2.erode(image, kernel, iterations=1)
    cv2.imshow("Original", image)
    cv2.imshow("Erosion", eroded)
    wait_and_save(eroded, "erosion.png")
    return eroded


def dilation_erosion():
    image = cv2.imread(str(IMAGE))
    if image is None:
        raise SystemExit("Impossible de lire " + str(IMAGE))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lower, upper = 290, 475
    canny = cv2.Canny(gray, lower, upper)
    # 1re fenêtre : dilatation. ESC passe à l'érosion du résultat
    dilated = dilation(canny, (3, 3))
    erosion(dilated, (3, 3))


if __name__ == "__main__":
    # canny_edge_detection()
    # dilation_erosion()
    shape_detection()
