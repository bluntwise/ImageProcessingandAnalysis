import argparse
import time
from pathlib import Path
from urllib.request import urlopen

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

MODEL_PATH = Path(__file__).parent / "res/mnist_ann_784_64_10.xml"

ACTIVATIONS = {
    "identity": cv2.ml.ANN_MLP_IDENTITY,
    "sigmoid": cv2.ml.ANN_MLP_SIGMOID_SYM,
    "gaussian": cv2.ml.ANN_MLP_GAUSSIAN,
    "relu": cv2.ml.ANN_MLP_RELU,
    "leakyrelu": cv2.ml.ANN_MLP_LEAKYRELU,
}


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


def to_categorical(digits, num_classes=10):
    # Équivalent de keras.utils.to_categorical : 3 devient [0, 0, 0, 1, 0, 0, 0, 0, 0, 0].
    return np.eye(num_classes, dtype=np.float32)[digits]


def preprocess(images):
    # Une ligne par image, pixels entre 0 et 1 pour ne pas saturer la sigmoïde.
    return images.reshape(len(images), -1).astype(np.float32) / 255


def create_ANN(layers, activation="sigmoid", iterations=100):
    ann = cv2.ml.ANN_MLP_create()
    ann.setLayerSizes(np.array(layers))
    ann.setTrainMethod(cv2.ml.ANN_MLP_BACKPROP)
    ann.setActivationFunction(ACTIVATIONS[activation])
    ann.setTermCriteria(
        (cv2.TermCriteria_EPS | cv2.TermCriteria_COUNT, iterations, 0.0001)
    )
    return ann


def save_model(model, filename):
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    model.save(str(filename))


def load_model(filename):
    if not Path(filename).is_file():
        raise SystemExit(f"Modèle introuvable : {filename}. Lancer d'abord sans --load.")
    return cv2.ml.ANN_MLP_load(str(filename))


def predict(ann, X):
    _, outputs = ann.predict(X)
    if np.isnan(outputs).any():
        raise SystemExit("L'entraînement a divergé (sorties NaN).")
    return outputs.argmax(axis=1)


def plot_predictions(images, digits, pred, title, rows=5, cols=10):
    rng = np.random.default_rng(42)
    indices = rng.choice(len(images), size=min(rows * cols, len(images)), replace=False)
    fig, axes = plt.subplots(rows, cols, figsize=(9, 6), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, indices):
        color = "green" if digits[i] == pred[i] else "red"
        ax.imshow(images[i], cmap="binary")
        ax.set_title(f"{digits[i]} ({pred[i]})", fontsize=10, color=color)
    fig.suptitle(title)


def browse_errors(images, digits, pred, rows=6, cols=12):
    # Toutes les erreurs, triées par vrai chiffre puis par prédiction.
    errors = np.flatnonzero(digits != pred)
    errors = errors[np.lexsort((pred[errors], digits[errors]))]
    per_page = rows * cols
    pages = max(1, -(-len(errors) // per_page))
    page = 0
    fig, axes = plt.subplots(rows, cols, figsize=(12, 7.5), layout="constrained")

    def draw():
        for ax in axes.flat:
            ax.clear()
            ax.axis("off")
        for ax, i in zip(axes.flat, errors[page * per_page:(page + 1) * per_page]):
            ax.imshow(images[i], cmap="binary")
            ax.set_title(f"{digits[i]} ({pred[i]})", fontsize=10, color="red")
        fig.suptitle(f"{len(errors)} erreurs · vrai chiffre (prédiction) · "
                     f"page {page + 1}/{pages} · flèches ← → pour naviguer")
        fig.canvas.draw_idle()

    def on_key(event):
        nonlocal page
        step = {"left": -1, "right": 1}.get(event.key)
        if step is not None:
            page = (page + step) % pages
            draw()

    fig.canvas.mpl_connect("key_press_event", on_key)
    draw()
    return fig


def parse_args():
    parser = argparse.ArgumentParser(description="Classification de MNIST par un ANN")
    parser.add_argument("--activation", choices=ACTIVATIONS, default="sigmoid")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--samples", type=int, default=60000, help="images d'entraînement")
    parser.add_argument("--load", action="store_true", help="charger le modèle sans réentraîner")
    parser.add_argument("--no-show", action="store_true", help="ne pas ouvrir de fenêtre")
    return parser.parse_args()


def main():
    args = parse_args()

    # Données
    x_train, y_train, x_test, y_test = load_mnist()
    x_train, y_train = x_train[:args.samples], y_train[:args.samples]

    # Prétraitement
    X_train, X_test = preprocess(x_train), preprocess(x_test)
    y_train_onehot = to_categorical(y_train)
    print(f"X_train: {X_train.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"X_test: {X_test.shape}")
    print(f"y_test: {y_test.shape}")
    print(f"y_train_onehot: {y_train_onehot.shape}")

    # Entraînement, ou chargement du modèle déjà entraîné
    if args.load:
        ann = load_model(MODEL_PATH)
        print(f"Modèle chargé : {MODEL_PATH}")
    else:
        cv2.setRNGSeed(42)
        ann = create_ANN([784, 64, 10], args.activation, args.iterations)
        print(f"Entraînement ({args.activation})…", flush=True)
        start = time.perf_counter()
        ann.train(X_train, cv2.ml.ROW_SAMPLE, y_train_onehot)
        print(f"Terminé en {time.perf_counter() - start:.0f} s")

    # Évaluation
    pred = predict(ann, X_test)
    if not args.load:
        save_model(ann, MODEL_PATH)
        print(f"Modèle enregistré : {MODEL_PATH}")
    print(f"Accuracy : {accuracy_score(y_test, pred):.4f}")
    print(confusion_matrix(y_test, pred))

    if not args.no_show:
        plot_predictions(x_test, y_test, pred, "Vrai chiffre (prédiction)")
        browse_errors(x_test, y_test, pred)
        plt.show()


if __name__ == "__main__":
    main()
