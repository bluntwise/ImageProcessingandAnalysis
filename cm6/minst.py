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


def show_random_result(X, Y, row, col, pred):
    fig, axarr = plt.subplots(row, col, figsize=(6, 6))
    for i in range(row):
        for j in range(col):
            index = np.random.randint(X.shape[0])
            axarr[i, j].imshow(X[index], cmap="binary")
            axarr[i, j].axis('off')
            axarr[i, j].text(0.5, 1, str(Y[index]), fontsize=12, c='g')
            axarr[i, j].text(10, 1, "(" + str(pred[index]) + ")", fontsize=12, c='r')
    print("The true label is shown in green, "
          "and the predicted value is shown within () in red.")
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
    k = 7
    results, acc, conf, class_rep = eval_for_one_k(knn, xtest, ytest, k, verbose=True)

    test_images = xtest.reshape(xtest.shape[0], w, h)
    results = results.ravel().astype(np.int32)
    show_random_result(test_images, ytest, 5, 10, results)

    # Uniquement les chiffres mal prédits.
    pred_err = np.where(ytest != results)[0]
    show_random_result(test_images[pred_err], ytest[pred_err], 5, 10, results[pred_err])
