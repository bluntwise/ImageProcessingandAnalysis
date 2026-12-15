import argparse
from pathlib import Path
from urllib.request import urlopen

import cv2
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def load_mnist():
    path = Path.home() / ".keras/datasets/mnist.npz"
    if not path.is_file():
        print("Téléchargement de MNIST…", flush=True)
        url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
        with urlopen(url, timeout=60) as response:
            data = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    with np.load(path) as data:
        return data["x_train"], data["y_train"], data["x_test"], data["y_test"]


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

def eval_for_one_k(knn, xtest, ytest, k, verbose=False):
    ret, result, neighbor, dist = knn.findNearest(xtest, k)
    acc = accuracy_score(ytest, result.ravel())
    conf = confusion_matrix(ytest, result)
    class_rep = classification_report(ytest, result)

    if verbose:
        print('Accuracy ' + str(acc))
        print('Confusion Matrix: ', conf)

    return result, acc, conf, class_rep


def show_random_result(X, Y, row, col, pred, title):
    fig, axarr = plt.subplots(row, col, figsize=(11, 7), layout="constrained")
    for ax in axarr.flat:
        ax.axis('off')
    indices = np.random.choice(len(X), size=min(row * col, len(X)), replace=False)
    for ax, index in zip(axarr.flat, indices):
        ok = Y[index] == pred[index]
        ax.imshow(X[index], cmap="binary")
        ax.set_title(f"vrai {Y[index]}\nprédit {pred[index]}", fontsize=9,
                     color="tab:green" if ok else "tab:red")
    fig.suptitle(title + "\nvert = bonne prédiction, rouge = erreur")
    plt.show()


def predict_for_k_values(knn, xtest, k_values):
    """Une seule recherche avec le plus grand k, puis un vote sur les k premiers voisins."""
    _, _, neighbors, _ = knn.findNearest(xtest, max(k_values))
    neighbors = neighbors.astype(np.int32)
    return {k: np.array([np.bincount(n[:k]).argmax() for n in neighbors]) for k in k_values}


def plot_k_accuracy(predictions, ytest):
    k_values = list(predictions)
    accuracies = [100 * accuracy_score(ytest, pred) for pred in predictions.values()]
    for k, acc in zip(k_values, accuracies):
        print(f"k = {k:3d} : accuracy {acc:.2f} %")
    best = int(np.argmax(accuracies))

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.plot(k_values, accuracies, marker="o")
    ax.scatter(k_values[best], accuracies[best], s=90, c="tab:red", zorder=3,
               label=f"Meilleur k = {k_values[best]} ({accuracies[best]:.2f} %)")
    ax.set(xlabel="k (nombre de voisins)", ylabel="Accuracy sur le test (%)",
           title="Influence de k sur la performance du KNN")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.show()


def show_k_differences(images, ytest, predictions, k_values, row=3, col=6):
    """Images dont la prédiction change selon k."""
    preds = np.array([predictions[k] for k in k_values])
    changed = np.flatnonzero((preds != preds[0]).any(axis=0))
    indices = np.random.choice(changed, size=min(row * col, len(changed)), replace=False)

    fig, axes = plt.subplots(row, col, figsize=(12, 9))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.1, hspace=0.65)
    for ax in axes.flat:
        ax.axis("off")
    for ax, index in zip(axes.flat, indices):
        ax.imshow(images[index], cmap="binary")
        ax.set_title(f"vrai {ytest[index]}", fontsize=10)
        for line, k in enumerate(k_values):
            pred = predictions[k][index]
            ax.text(0.5, -0.04 - 0.13 * line, f"k={k} : {pred}", transform=ax.transAxes,
                    ha="center", va="top", fontsize=9,
                    color="tab:green" if pred == ytest[index] else "tab:red")
    fig.suptitle(f"Mêmes images, prédictions différentes selon k ({len(changed)} images concernées)"
                 "\nvert = bonne prédiction, rouge = erreur")
    plt.show()


if __name__ == "__main__":
    print("Loading MINST ...")
    xtrain, ytrain, xtest, ytest = load_mnist()

    fig = plot_samples(xtrain, ytrain)
    plt.show()

    w, h = xtrain[0, :, :].shape
    xtrain = xtrain.reshape(xtrain.shape[0], w * h).astype(np.float32)
    xtest = xtest.reshape(xtest.shape[0], w * h).astype(np.float32)

    ytrain = np.int32(ytrain)
    ytest = np.int32(ytest)

    knn = cv2.ml.KNearest_create()
    knn.train(xtrain, cv2.ml.ROW_SAMPLE, ytrain)
    k = 3
    results, acc, conf, class_rep = eval_for_one_k(knn, xtest, ytest, k, verbose=True)

    test_images = xtest.reshape(xtest.shape[0], w, h)
    results = results.ravel().astype(np.int32)
    show_random_result(test_images, ytest, 5, 10, results,
                       f"KNN (k={k}) · 50 images de test au hasard · accuracy {acc:.2%}")

    pred_err = np.where(ytest != results)[0]
    show_random_result(test_images[pred_err], ytest[pred_err], 5, 10, results[pred_err],
                       f"KNN (k={k}) · uniquement des erreurs ({len(pred_err)} sur {len(ytest)})")

    predictions = predict_for_k_values(knn, xtest, [1, 3, 5, 7, 9, 15, 25, 51, 101])
    plot_k_accuracy(predictions, ytest)
    show_k_differences(test_images, ytest, predictions, [1, 7, 101])
