import cv2
import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import load_iris, make_blobs, make_circles
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

KERNELS = {
    "linéaire": cv2.ml.SVM_LINEAR,
    "gaussien (RBF)": cv2.ml.SVM_RBF,
    "polynomial": cv2.ml.SVM_POLY,
}


def train_svm(X, y, kernel, C=1.0):
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(KERNELS[kernel])
    svm.setC(C)         # C grand = on tolère peu d'erreurs d'entraînement
    svm.setGamma(1)     # utilisé par les kernels gaussien et polynomial
    svm.setDegree(2)    # utilisé par le kernel polynomial
    svm.setCoef0(1)     # utilisé par le kernel polynomial
    svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100000, 1e-6))
    svm.train(X.astype(np.float32), cv2.ml.ROW_SAMPLE, y.astype(np.int32))
    return svm


def eval_svm(svm, xtest, ytest, verbose=False):
    _, result = svm.predict(xtest.astype(np.float32))
    result = result.ravel().astype(np.int32)
    acc = accuracy_score(ytest, result)

    if verbose:
        print("Accuracy " + str(acc))
        print("Confusion Matrix:\n", confusion_matrix(ytest, result))
        print("Classification Report:\n", classification_report(ytest, result))

    return result, acc


def plot_points(ax, X, y):
    ax.scatter(X[y == 0, 0], X[y == 0, 1], s=20, marker="o", c="tab:olive", label="Classe 0")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], s=20, marker="x", c="tab:cyan", label="Classe 1")


def plot_decision(ax, svm, X, y):
    """Trace les points, la frontière (trait plein) et les marges (pointillés)."""
    plot_points(ax, X, y)

    # On calcule le score du SVM sur une grille de points :
    # score = 0 sur la frontière, -1 et +1 sur les marges.
    x_min, y_min = X.min(axis=0) - 0.3
    x_max, y_max = X.max(axis=0) + 0.3
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
    grid = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float32)
    _, score = svm.predict(grid, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)
    ax.contour(xx, yy, score.reshape(xx.shape), levels=[-1, 0, 1],
               colors="black", linestyles=["--", "-", "--"])

    # Avec un kernel linéaire, OpenCV range les vrais vecteurs de support à part.
    if svm.getKernelType() == cv2.ml.SVM_LINEAR:
        vectors = svm.getUncompressedSupportVectors()
    else:
        vectors = svm.getSupportVectors()
    ax.scatter(vectors[:, 0], vectors[:, 1], s=120, facecolors="none", edgecolors="tab:red",
               label=f"Vecteurs de support ({len(vectors)})")


def show_linear_svm():
    """Deux groupes séparables par une droite."""
    X, y = make_blobs(n_samples=300, centers=2, cluster_std=0.4, random_state=0)
    svm = train_svm(X, y, "linéaire", C=100)

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    plot_decision(ax, svm, X, y)
    ax.set_title("SVM linéaire · la frontière qui maximise la marge\n"
                 "trait plein = frontière, pointillés = marges")
    ax.legend()
    plt.show()


def show_kernels(X, y):
    """Les mêmes données avec chaque kernel."""
    X_train, X_test, ytrain, ytest = train_test_split(X, y, test_size=0.3, random_state=1)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    for ax, kernel in zip(axes, KERNELS):
        svm = train_svm(X_train, ytrain, kernel)
        _, acc = eval_svm(svm, X_test, ytest)
        print(f"Cercles, kernel {kernel} : accuracy {acc:.2%}")
        plot_decision(ax, svm, X_train, ytrain)
        ax.set_title(f"Kernel {kernel}\naccuracy (test) {acc:.2%}")
        ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("Données non séparables par une droite · effet du kernel")
    plt.show()


def show_gaussian_3d(X, y):
    """Ajoute une hauteur z : proche du centre = haut, loin du centre = bas."""
    z = np.exp(-2 * (X[:, 0] ** 2 + X[:, 1] ** 2))

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(X[y == 0, 0], X[y == 0, 1], z[y == 0], marker="o", c="tab:olive", label="Classe 0")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], z[y == 1], marker="x", c="tab:cyan", label="Classe 1")
    ax.set(xlabel="x", ylabel="y", zlabel="z (gaussienne)",
           title="Idée du kernel gaussien · en 3D, un plan suffit à séparer")
    ax.legend()
    plt.show()


def show_confusion(ytest, result, names, title):
    conf = confusion_matrix(ytest, result)
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ax.imshow(conf, cmap="Blues")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, conf[i, j], ha="center", va="center", fontsize=14,
                    color="white" if conf[i, j] > conf.max() / 2 else "black")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set(xlabel="Classe prédite", ylabel="Vraie classe", title=title)
    plt.show()


if __name__ == "__main__":
    # 1. Cas simple : une droite suffit.
    show_linear_svm()

    # 2. Cas non linéaire : un cercle dans un autre, il faut un kernel.
    X, y = make_circles(n_samples=400, factor=0.3, noise=0.1, random_state=0)
    show_kernels(X, y)
    show_gaussian_3d(X, y)

    # 3. Vraies données : 3 espèces d'iris, 4 mesures par fleur.
    iris = load_iris()
    X_train, X_test, ytrain, ytest = train_test_split(
        iris.data, iris.target, test_size=0.3, random_state=1)

    for kernel in KERNELS:
        print(f"\n=== Iris, kernel {kernel} ===")
        svm = train_svm(X_train, ytrain, kernel)
        result, acc = eval_svm(svm, X_test, ytest, verbose=True)
        if kernel == "linéaire":
            show_confusion(ytest, result, iris.target_names,
                           f"Iris · SVM {kernel} · accuracy {acc:.2%}")
