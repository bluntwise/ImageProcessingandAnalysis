import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs


def main():
    parser = argparse.ArgumentParser(description="K-means sur deux groupes de points en 2D")
    parser.add_argument("--output", type=Path, help="enregistrer la figure sans ouvrir de fenêtre")
    args = parser.parse_args()

    points, _ = make_blobs(n_samples=600, centers=2, cluster_std=2.8, random_state=1)
    points = np.float32(points)
    max_iter = cv2.TERM_CRITERIA_MAX_ITER
    epsilon = cv2.TERM_CRITERIA_EPS
    examples = [
        ("Premier résultat", (max_iter, 1, 0), 1),
        ("Après plusieurs itérations", (max_iter, 4, 0), 1),
        ("Convergence", (max_iter | epsilon, 100, 1.0), 100),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True, layout="constrained")
    axes[0, 0].scatter(points[:, 0], points[:, 1], s=10, color="gray")
    axes[0, 0].set_title("Données brutes")
    for ax, (title, criteria, attempts) in zip(axes.ravel()[1:], examples):
        cv2.setRNGSeed(42)
        inertia, labels, centers = cv2.kmeans(
            points, 2, None, criteria, attempts, cv2.KMEANS_RANDOM_CENTERS
        )
        # Garder le même marqueur pour le groupe de gauche d'une figure à l'autre.
        groups = centers[:, 0].argsort()
        for group, marker in zip(groups, ("o", "x")):
            members = points[labels[:, 0] == group]
            ax.scatter(members[:, 0], members[:, 1], s=10, marker=marker)
        ax.scatter(centers[:, 0], centers[:, 1], s=70, marker="D", color="black")
        ax.set_title(f"{title}\nInertie = {inertia:.2f}")
    for ax in axes.ravel():
        ax.set(xlabel="X", ylabel="Y", aspect="equal")

    if args.output is None:
        plt.show()
    else:
        fig.savefig(args.output, dpi=150)
        print(f"Figure enregistrée dans {args.output}")


if __name__ == "__main__":
    main()
