"""Détourage et effets de fond par contours, HSV, masque ou segmentation."""

import argparse
from functools import partial
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cm1.src.utils.ImageProcessing import ImageProcessing


DEFAULT_BIRD = ROOT / "cm1/img/bird.png"
DEFAULT_FLOWER = ROOT / "cm3/imgs/flower.png"
DEFAULT_ML_IMAGE = ROOT / "detector/imgs/basketball.png"
DEFAULT_BACKGROUND = ROOT / "cm1/img/bus_fight_frame.jpg"
DEFAULT_WEIGHTS = (
    Path.home() / "Library/Caches/image-processing-cm4/deeplabv3_xception_tf_dim_ordering_tf_kernels.h5"
)

CONTOUR_SLIDERS = (
    ("GS Blur", 3, 51),
    ("Lower", 103, 300),
    ("Upper", 153, 300),
    ("Dilate", 1, 25),
    ("Erode", 1, 25),
)

HSV_SLIDERS = (
    ("Hue Min", 25, 179),
    ("Hue Max", 81, 179),
    ("Sat Min", 0, 255),
    ("Sat Max", 255, 255),
    ("Val Min", 0, 255),
    ("Val Max", 162, 255),
)

BLUR_SLIDERS = (
    ("K-Size", 9, 51),
    ("Sigma", 22, 50),
    ("Gauss/Median", 0, 1),
    ("Color/Gray", 0, 1),
)

def preview_hsv(processor, h_min, h_max, s_min, s_max, v_min, v_max):
    result, foreground = processor.remove_bg_by_color(
        (h_min, s_min, v_min), (h_max, s_max, v_max), clean_mask=True
    )
    return result, cv2.bitwise_not(foreground[:, :, 0])


def preview_mask(processor, mask):
    result, foreground = processor.remove_background_by_mask(mask)
    return result, cv2.bitwise_not(foreground)


def save_result(output, result):
    try:
        saved = cv2.imwrite(str(output), result)
    except cv2.error:
        saved = False
    print(f"Image enregistrée dans {output}" if saved else f"Impossible d’enregistrer {output}")


def show_ml_results(results, output):
    titles = ("Remove Background", "Gray Background", "Blur Background", "Change Background")
    height, width = results[0].shape[:2]
    scale = min(450 / width, 285 / height, 1)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    try:
        for index, (title, result) in enumerate(zip(titles, results)):
            cv2.imshow(title, cv2.resize(result, size, interpolation=cv2.INTER_AREA))
            cv2.moveWindow(title, 20 + (index % 2) * (size[0] + 20), 40 + (index // 2) * (size[1] + 55))
        while True:
            key = cv2.waitKey(0) & 0xFF
            if key == 27:
                break
            if key == ord("s"):
                save_result(output, results[-1])
    finally:
        cv2.destroyAllWindows()


def show_previews(processor, sliders, process, *, title="Background Removed", output=None):
    parameters, mask_window = "Parameters", "Mask"
    height, width = processor.image.shape[:2]
    scale = min(390 / width, 390 / height, 1)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))

    try:
        if sliders:
            cv2.namedWindow(parameters, cv2.WINDOW_NORMAL)
            for label, initial, maximum in sliders:
                cv2.createTrackbar(label, parameters, initial, maximum, lambda _: None)
            cv2.resizeWindow(parameters, 460, 230)
            cv2.moveWindow(parameters, 20, 40)

        for index, window in enumerate((mask_window, title, "Original")):
            cv2.namedWindow(window)
            cv2.moveWindow(window, 20 + index * (size[0] + 20), 310 if sliders else 40)
        processor.show_image(image=cv2.resize(processor.image, size, interpolation=cv2.INTER_AREA))

        previous = None
        while True:
            settings = tuple(cv2.getTrackbarPos(label, parameters) for label, _, _ in sliders)
            if settings != previous:
                result, mask = process(*settings)
                cv2.imshow(mask_window, cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST))
                cv2.imshow(title, cv2.resize(result, size, interpolation=cv2.INTER_AREA))
                previous = settings
            key = cv2.waitKey(15) & 0xFF
            if key == 27:
                break
            if key == ord("s") and output is not None:
                save_result(output, result)
    finally:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Échap pour quitter, S pour enregistrer.")
    parser.add_argument("mode", choices=("contour", "hsv", "mask", "blur", "ml"), nargs="?", default="contour")
    parser.add_argument("image", type=Path, nargs="?", help="image à traiter")
    parser.add_argument("--mask", type=Path, help="masque manuel avec le sujet en blanc (mask et blur)")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="poids DeepLabv3+ de PixelLib")
    parser.add_argument("--background", type=Path, default=DEFAULT_BACKGROUND, help="image de remplacement (ml)")
    parser.add_argument("--output", type=Path, help="fichier à enregistrer avec S")
    args = parser.parse_args()

    if args.mode in ("mask", "blur") and (args.image is None or args.mask is None):
        parser.error(f"le mode {args.mode} demande une image et --mask")
    default_image = {"hsv": DEFAULT_FLOWER, "ml": DEFAULT_ML_IMAGE}.get(args.mode, DEFAULT_BIRD)
    image = args.image or default_image
    processor = ImageProcessing("Original", str(image))
    if processor.image is None:
        parser.error(f"impossible de lire {image}")

    output = args.output or Path(f"cm4-{args.mode}.png")
    if args.mode == "ml":
        if not args.weights.is_file():
            parser.error(f"poids PixelLib introuvables ({args.weights}). Voir cm4/README.md.")
        if cv2.imread(str(args.background)) is None:
            parser.error(f"impossible de lire l’image de remplacement {args.background}")
        try:
            results = processor.background_effects_by_ml(args.weights, args.background)
        except ImportError as error:
            parser.error(f"PixelLib indisponible ({error}). Voir cm4/README.md.")
        show_ml_results(results, output)
        return

    title = "Background Removed"
    if args.mode in ("mask", "blur"):
        mask = cv2.imread(str(args.mask), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            parser.error(f"impossible de lire le masque {args.mask}")
        if mask.shape != processor.image.shape[:2]:
            parser.error("le masque et l’image doivent avoir les mêmes dimensions")
        if args.mode == "blur":
            sliders = BLUR_SLIDERS
            process = lambda size, sigma, median, gray: processor.blur_background(
                mask, size, sigma, median=bool(median), grayscale=bool(gray)
            )
            title = "Background Blurred"
        else:
            sliders = ()
            process = partial(preview_mask, processor, mask)
    elif args.mode == "hsv":
        sliders = HSV_SLIDERS
        process = partial(preview_hsv, processor)
    else:
        sliders = CONTOUR_SLIDERS
        process = processor.remove_background_by_contour

    show_previews(processor, sliders, process, title=title, output=output)


if __name__ == "__main__":
    main()
