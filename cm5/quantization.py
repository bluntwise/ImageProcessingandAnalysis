import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def count_colors(image):
    return len(np.unique(image.reshape(-1, 3), axis=0))


def quantize(image, k):
    pixels = np.float32(image.reshape(-1, 3))
    criteria = (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 10, 1.0)
    _, labels, centers = cv2.kmeans(
        pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
    )
    palette = np.uint8(centers)
    return palette[labels.ravel()].reshape(image.shape)


def color_wheel():
    y, x = np.mgrid[-120:121, -120:121]
    hue = np.mod(np.degrees(np.arctan2(y, x)), 360) / 2
    hsv = np.full((*hue.shape, 3), 255, dtype=np.uint8)
    hsv[:, :, 0] = hue
    wheel = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    radius = np.hypot(x, y)
    wheel[(radius < 30) | (radius > 110)] = 255
    return wheel


def main():
    parser = argparse.ArgumentParser(description="Quantification des couleurs par K-means")
    default_image = Path(__file__).resolve().parents[1] / "cm3/imgs/flower.png"
    parser.add_argument("image", nargs="?", type=Path, default=default_image)
    parser.add_argument("--output", type=Path, help="enregistrer la figure")
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"impossible de lire {args.image}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    cv2.setRNGSeed(42)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), layout="constrained")
    examples = [(image, (32, 16, 8), args.image.stem), (color_wheel(), (8, 6, 3), "Roue")]
    for row, (original, palette_sizes, name) in zip(axes, examples):
        colors = count_colors(original)
        row[0].imshow(original)
        row[0].set_title(f"{name} · Original\n{colors} couleurs")
        for ax, k in zip(row[1:], palette_sizes):
            reduced = quantize(original, min(k, colors))
            ax.imshow(reduced)
            ax.set_title(f"k = {k}\n{count_colors(reduced)} couleurs")
        for ax in row:
            ax.axis("off")

    if args.output is None:
        plt.show()
    else:
        fig.savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()
