import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

from utils import ImageProcessing as ImgProc
from utils import drawing as dw
from utils import histogram as hg

# Dossier img/ résolu depuis ce fichier : le script marche quel que soit le dossier de lancement
IMG_DIR = Path(__file__).resolve().parent.parent / "img"


def change_brightness(value):
    global brightness
    brightness = value - 128

def change_contrast(value):
    global contrast
    contrast = float(value) / 100

def change_hue(value):
    global hue
    hue = value - 90

def change_saturation(value):
    global saturation
    saturation = value - 128

def change_value(value):
    global val
    val = value - 128

def change_alpha(value):
    global alpha
    alpha = float(value) / 100

def blendTwoImages(path1, path2):

    global alpha 
    alpha = 0.5

    title = "Blend two images"
    iproc = ImgProc.ImageProcessing(title, path1)
    if iproc.image is None:
        raise SystemExit("Impossible de lire " + path1)
    toBlend = cv2.imread(path2)
    if toBlend is None:
        raise SystemExit("Impossible de lire " + path2)

    cv2.namedWindow(title)

    cv2.createTrackbar("Alpha", title, 50, 100, change_alpha)

    while True:
        blended_image = iproc.blend(toBlend, alpha)
        iproc.show_image(image=blended_image)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            cv2.imwrite(str(IMG_DIR / "blended_image.jpg"), blended_image)
            
            break
    cv2.destroyAllWindows()


def blendTwoImagesWithMask(imageFile1, imageFile2):
    title = "Blend Two Images With Mask"
    iproc = ImgProc.ImageProcessing(title, imageFile1)
    if iproc.image is None:
        raise SystemExit("Impossible de lire " + imageFile1)

    # Affiche chaque étape réduite (hauteur 450 px) et la range dans une grille de 4 colonnes,
    # pour que les fenêtres ne s'empilent pas les unes sur les autres
    DISPLAY_H = 450
    position = [0]

    def show(name, image):
        h, w = image.shape[:2]
        small = cv2.resize(image, (int(w * DISPLAY_H / h), DISPLAY_H))
        iproc.show_image(title=name, image=small)
        col, row = position[0] % 4, position[0] // 4
        cv2.moveWindow(name, col * (small.shape[1] + 10), row * (DISPLAY_H + 40))
        position[0] += 1

    show("Original Image 1", iproc.image)

    toBlend = cv2.imread(imageFile2)
    if toBlend is None:
        raise SystemExit("Impossible de lire " + imageFile2)
    # Image 2 à la taille de l'image 1 pour que le masque corresponde aux deux
    toBlend = cv2.resize(toBlend, iproc.image.shape[1::-1])
    show("Original Image 2", toBlend)

    # Masque blanc partout sauf sur le fond blanc de l'image 2 (S faible, V élevé)
    _, mask = iproc.remove_bg_by_color(hsv_lower=(0, 0, 200),
                                       hsv_upper=(180, 30, 255),
                                       image=toBlend)
    show("Mask from Original Image 2", mask)
    show("(1-Mask)", 255 - mask)

    blend = cv2.bitwise_and(toBlend, mask)            # image 2 sans son fond
    fond = cv2.bitwise_and(iproc.image, 255 - mask)   # image 1 trouée là où va l'image 2
    result = cv2.add(blend, fond)                     # = iproc.blend_with_mask(toBlend, mask)

    show("Blend", blend)
    show("Fond Blend", fond)
    show(title, result)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    


def adjust_background_removal(image_path):
    iproc = ImgProc.ImageProcessing("Original", str(image_path))
    if iproc.image is None:
        raise SystemExit(f"Impossible de lire {image_path}")

    parameters = "Parameters"
    mask_window = "Mask"
    result_window = "Background Removed"
    sliders = (
        ("Hue Min", 0, 179),
        ("Hue Max", 179, 179),
        ("Sat Min", 0, 255),
        ("Sat Max", 30, 255),
        ("Val Min", 200, 255),
        ("Val Max", 255, 255),
    )
    height, width = iproc.image.shape[:2]
    scale = min(1, 420 / width, 380 / height)
    preview_size = (max(1, round(width * scale)), max(1, round(height * scale)))

    try:
        cv2.namedWindow(parameters, cv2.WINDOW_NORMAL)
        for name, initial, maximum in sliders:
            cv2.createTrackbar(name, parameters, initial, maximum, lambda _: None)
        cv2.resizeWindow(parameters, 420, 240)
        cv2.moveWindow(parameters, 20, 40)

        cv2.namedWindow(mask_window)
        cv2.namedWindow(result_window)
        cv2.moveWindow(mask_window, 20, 320)
        cv2.moveWindow(result_window, 40 + preview_size[0], 320)

        while True:
            thresholds = tuple(cv2.getTrackbarPos(name, parameters) for name, _, _ in sliders)
            result, mask = iproc.remove_bg_by_color(
                thresholds[::2], thresholds[1::2], clean_mask=True
            )
            background_mask = cv2.bitwise_not(mask)
            cv2.imshow(
                mask_window,
                cv2.resize(background_mask, preview_size, interpolation=cv2.INTER_NEAREST),
            )
            cv2.imshow(result_window, cv2.resize(result, preview_size, interpolation=cv2.INTER_AREA))

            if (cv2.waitKey(10) & 0xFF) == 27:
                break
    finally:
        cv2.destroyAllWindows()


def compareBlends(path1, path2):
    """Fenêtre de comparaison : blend (alpha) | masque HSV | blend_with_mask."""

    title = "Compare blends"
    iproc = ImgProc.ImageProcessing(title, path1)
    if iproc.image is None:
        raise SystemExit("Impossible de lire " + path1)
    toBlend = cv2.imread(path2)
    if toBlend is None:
        raise SystemExit("Impossible de lire " + path2)

    cv2.namedWindow(title)

    # Valeurs par défaut : plage jaune/orange de la bouteille
    cv2.createTrackbar("Alpha", title, 50, 100, lambda v: None)
    cv2.createTrackbar("H min", title, 10, 179, lambda v: None)
    cv2.createTrackbar("H max", title, 35, 179, lambda v: None)
    cv2.createTrackbar("S min", title, 80, 255, lambda v: None)
    cv2.createTrackbar("V min", title, 80, 255, lambda v: None)

    def label(image, text):
        return cv2.putText(image.copy(), text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    while True:
        alpha = cv2.getTrackbarPos("Alpha", title) / 100
        hsv_lower = np.array([cv2.getTrackbarPos("H min", title),
                              cv2.getTrackbarPos("S min", title),
                              cv2.getTrackbarPos("V min", title)])
        hsv_upper = np.array([cv2.getTrackbarPos("H max", title), 255, 255])

        blended = iproc.blend(toBlend, alpha)
        _, mask = iproc.remove_bg_by_color(hsv_lower, hsv_upper)
        masked = iproc.blend_with_mask(toBlend, mask)

        comparison = np.hstack([label(blended, "blend alpha=%.2f" % alpha),
                                label(mask, "mask"),
                                label(masked, "blend_with_mask")])
        iproc.show_image(image=comparison)

        key = cv2.waitKey(1) & 0xFF
        # q pour quitter, ou fermeture de la fenêtre avec la croix
        if key == ord("q") or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            cv2.imwrite(str(IMG_DIR / "comparison.jpg"), comparison)
            break
    cv2.destroyAllWindows()


# --- Perspective warping : 4 clics pour redresser une zone de l'image ---

drawing = False
final_color = (0, 0, 255)      # polygone validé (rouge)
drawing_color = (0, 0, 125)    # segment en cours de tracé (rouge foncé)
width, height = 320, 480       # taille de l'image redressée
points = []
img = None            # image affichée (avec le tracé en cours)
img_bk = None         # image de fond, sans le segment qui suit la souris
iproc = None
warped_image = None


def on_mouse(event, x, y, flags, param):
    global points, drawing, img, img_bk, iproc, warped_image
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        add_point(points, (x, y))
        if len(points) == 4:
            draw_polygon(img, points, (x, y), True)
            drawing = False
            # Le polygone final reste affiché pour les prochains tracés
            img_bk = img.copy()
            # Ordre attendu : haut-gauche, haut-droite, bas-droite, bas-gauche
            warped_image = iproc.perspective_warp(points, width, height)
            points.clear()
            iproc.show_image(title="Perspective Warping", image=warped_image)
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            # On repart du fond pour effacer le segment précédent
            img = img_bk.copy()
            draw_polygon(img, points, (x, y))


def add_point(points, curr_pt):
    print("Adding point #%d with position (%d,%d)" % (len(points), curr_pt[0], curr_pt[1]))
    points.append(curr_pt)


def draw_polygon(img, points, curr_pt, is_final=False):
    if len(points) > 0:
        if not is_final:
            # Polygone ouvert + segment entre le dernier point et la souris
            dw.draw_polylines(img, points, False, final_color)
            dw.draw_line(img, points[-1], curr_pt, drawing_color)
        else:
            dw.draw_polylines(img, points, True, final_color)
        for point in points:
            dw.draw_circle(img, point, 2, final_color, 2)
            dw.draw_text(img, str(point), point, color=final_color, font_scale=0.5)


def print_instruction(img):
    txt_instruction = "Left click to specify four points to warp image. ESC to exit, 's' to save"
    dw.draw_text(img, txt_instruction, (10, 20), 0.5, (255, 255, 255))
    print(txt_instruction)


def perspectiveWarping(path):
    global img, img_bk, iproc, warped_image

    title = "Perspective Warping - source"
    iproc = ImgProc.ImageProcessing(title, path)
    if iproc.image is None:
        raise SystemExit("Impossible de lire " + path)

    # Copie pour ne pas dessiner sur l'image d'origine (utilisée par perspective_warp)
    img_bk = iproc.image.copy()
    print_instruction(img_bk)
    img = img_bk.copy()

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, on_mouse)

    while True:
        iproc.show_image(image=img)
        key = cv2.waitKey(1) & 0xFF
        # ESC ou fermeture de la fenêtre avec la croix
        if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("s"):
            if warped_image is None:
                print("Rien à enregistrer : cliquer d'abord 4 points")
            else:
                out = IMG_DIR / "warped_image.jpg"
                cv2.imwrite(str(out), warped_image)
                print("Enregistré :", out)
    cv2.destroyAllWindows()


# --- Flou gaussien avec taille de noyau réglable ---

def change_ksize(value):
    global ksize
    # GaussianBlur exige une taille de noyau impaire
    if value % 2 == 0:
        ksize = (value + 1, value + 1)
    else:
        ksize = (value, value)


def gaussianBlur(path):
    global ksize
    ksize = (5, 5)

    title = "Gaussian Blur"
    iproc = ImgProc.ImageProcessing("Original", path)
    if iproc.image is None:
        raise SystemExit("Impossible de lire " + path)
    iproc.show_image()

    cv2.namedWindow(title)
    cv2.createTrackbar("K-Size", title, 5, 21, change_ksize)

    while True:
        blur = iproc.blur(ksize)
        iproc.show_image(title=title, image=blur)
        key = cv2.waitKey(10) & 0xFF
        # ESC ou fermeture de la fenêtre avec la croix
        if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
        # 's' pour enregistrer
        elif key == ord("s"):
            out = IMG_DIR / "blur_image.png"
            cv2.imwrite(str(out), blur)
            print("Fichier enregistré : " + str(out))
    cv2.destroyAllWindows()


# --- Flou médian avec taille de noyau réglable ---

def change_median_ksize(value):
    global median_ksize
    # medianBlur exige une taille de noyau impaire
    median_ksize = value + 1 if value % 2 == 0 else value


def medianBlur(path):
    global median_ksize
    median_ksize = 5

    title = "Median Blur"
    iproc = ImgProc.ImageProcessing("Original", path)
    if iproc.image is None:
        raise SystemExit("Impossible de lire " + path)
    iproc.show_image()

    cv2.namedWindow(title)
    cv2.createTrackbar("K-Size", title, 5, 21, change_median_ksize)

    while True:
        median = iproc.median_blur(median_ksize)
        iproc.show_image(title=title, image=median)
        key = cv2.waitKey(10) & 0xFF
        # ESC ou fermeture de la fenêtre avec la croix
        if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
        # 's' pour enregistrer
        elif key == ord("s"):
            out = IMG_DIR / "median_blur_image.png"
            cv2.imwrite(str(out), median)
            print("Fichier enregistré : " + str(out))
    cv2.destroyAllWindows()


if __name__ == "__main__":

    if sys.argv[1:2] == ["background"]:
        image_path = Path(sys.argv[2]) if len(sys.argv) > 2 else IMG_DIR / "bird.png"
        adjust_background_removal(image_path)
        sys.exit()

    PATH = str(IMG_DIR / "william.jpg")
    # gaussianBlur(PATH)
    # medianBlur(PATH)
    # Histogrammes : les figures s'ouvrent ensemble, toutes les fermer pour quitter
    img = hg.make_test_image()
    cv2.imshow("Image", img)
    hg.show_histogram(img)
    hg.show_histogram_gray(img)
    hg.show_histogram_gray_alt(img)
    hg.show_histogram_color(cv2.imread(PATH))   # image couleur : william.jpg
    plt.show()
    cv2.destroyAllWindows()
    # perspectiveWarping(str(IMG_DIR / "bus_fight_frame.jpg"))

    # bird.png : personnage sur fond blanc, adapté au masque HSV
    # blendTwoImagesWithMask(str(IMG_DIR / "bus_fight_frame.jpg"), str(IMG_DIR / "bird.png"))

    # path1 = str(IMG_DIR / "william.jpg")
    # path2 = str(IMG_DIR / "bus_fight_frame.jpg")

    # # python src/main.py          -> fenêtre de comparaison
    # # python src/main.py blend    -> blend simple avec slider alpha
    # # python src/main.py mask     -> blend avec masque (fond blanc de l'image 2 retiré)
    # mode = sys.argv[1] if len(sys.argv) > 1 else ""
    # if mode == "blend":
    #     blendTwoImages(path1, path2)
    # elif mode == "mask":
    #     blendTwoImagesWithMask(str(IMG_DIR / "bus_fight_frame.jpg"), str(IMG_DIR / "bird.png"))
    # else:
    #     compareBlends(path1, path2)


    # cropped = img_processor.crop((150, 150), (350, 450))
    # img_processor.show_image("cropped", cropped)

    # rotated = img_processor.rotate(45)
    # img_processor.show_image("rotated", rotated)

    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
