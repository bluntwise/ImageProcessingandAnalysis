import argparse
from pathlib import Path
from urllib.request import urlopen

import cv2
import matplotlib.pyplot as plt
import numpy as np


def load_mnist():
    # Même archive et même dossier de cache que keras.datasets.mnist.
    path = Path.home() / ".keras/datasets/mnist.npz"
    if not path.is_file():
        print("Téléchargement de MNIST…", flush=True)
        url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
        with urlopen(url, timeout=60) as response:
            data = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    with np.load(path) as data:
        return (data["x_train"], data["y_train"]), (data["x_test"], data["y_test"])


def plot_samples(images, digits):
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(10, 10, figsize=(7, 7), layout="constrained")
    for digit, row in enumerate(axes):
        indices = rng.choice(np.flatnonzero(digits == digit), size=len(row), replace=False)
        for ax, index in zip(row, indices):
            ax.imshow(images[index], cmap="binary", vmin=0, vmax=255)
            ax.set(xticks=[], yticks=[])
            ax.set_frame_on(False)
        row[0].set_ylabel(str(digit), rotation=0, labelpad=8)
    fig.suptitle("MNIST · exemples d’entraînement par chiffre")
    return fig


def main():
    parser = argparse.ArgumentParser(description="Regroupement des chiffres MNIST par K-means")
    parser.add_argument("--output", type=Path, help="enregistrer les centroïdes et les exemples")
    args = parser.parse_args()

    (x_train, y_train), (x_test, y_test) = load_mnist()
    print("Entraînement", x_train.shape, y_train.shape, flush=True)
    print("Test", x_test.shape, y_test.shape, flush=True)

    samples = plot_samples(x_train, y_train)

    # K-means reçoit uniquement les intensités des pixels.
    pixels = x_train.reshape(len(x_train), -1).astype(np.float32)
    num_groups = 10
    criteria = (cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    print("Calcul des centroïdes…", flush=True)
    cv2.setRNGSeed(42)
    _, labels, centers = cv2.kmeans(
        pixels, num_groups, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
    )

    fig, axes = plt.subplots(1, num_groups, figsize=(8, 1.6), layout="constrained")
    counts = np.bincount(labels.ravel(), minlength=num_groups)
    for group, (ax, center) in enumerate(zip(axes, centers)):
        ax.imshow(center.reshape(x_train.shape[1:]), cmap="binary", vmin=0, vmax=255)
        ax.axis("off")
        print(f"Groupe {group} · {counts[group]} images")
    fig.suptitle("MNIST · centroïdes obtenus par K-means")

    if args.output is None:
        plt.show()
    else:
        fig.savefig(args.output, dpi=150)
        samples_path = args.output.with_name(f"{args.output.stem}-examples{args.output.suffix}")
        samples.savefig(samples_path, dpi=150)


if __name__ == "__main__":
    main()
