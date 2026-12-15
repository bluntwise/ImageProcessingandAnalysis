import cv2
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from minst import load_mnist, show_random_result


def train_svm(xtrain, ytrain, iterations):
    svm = cv2.ml.SVM_create()
    svm.setKernel(cv2.ml.SVM_RBF)
    svm.setGamma(0.02)
    svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, iterations, 1e-6))
    svm.train(xtrain, cv2.ml.ROW_SAMPLE, ytrain)
    return svm


def eval_svm(svm, xtest, ytest, verbose=False):
    predict = svm.predict(xtest)
    results = np.uint8(predict[1])
    results = np.hstack(results)
    acc = accuracy_score(ytest, results)

    if verbose:
        print("Accuracy " + str(acc))
        print("Confusion Matrix:\n", confusion_matrix(ytest, results))
        print("Classification Report:\n", classification_report(ytest, results))

    return results, acc


def plot_iterations(iterations, accuracies):
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.plot(iterations, accuracies, marker="o")
    for n, acc in zip(iterations, accuracies):
        ax.annotate(f"{acc:.1f} %", (n, acc), xytext=(0, 8), textcoords="offset points", ha="center")
    ax.set_xscale("log")
    ax.set_xticks(iterations, iterations)
    ax.margins(y=0.15)
    ax.set(xlabel="Nombre maximum d'itérations", ylabel="Accuracy sur le test (%)",
           title="Influence du nombre d'itérations sur le SVM RBF")
    ax.grid(alpha=0.3)
    plt.show()


if __name__ == "__main__":
    print("Loading MNIST ...")
    xtrain, ytrain, xtest, ytest = load_mnist()

    w, h = xtrain[0].shape
    # Pixels entre 0 et 1 : sinon les distances sont énormes et le kernel RBF vaut toujours 0.
    xtrain = xtrain.reshape(xtrain.shape[0], w * h).astype(np.float32) / 255
    xtest = xtest.reshape(xtest.shape[0], w * h).astype(np.float32) / 255
    ytrain = np.int32(ytrain)
    ytest = np.int32(ytest)

    # Effet du nombre d'itérations.
    print("Training SVM (quelques minutes) ...")
    iterations = [10, 30, 100, 300, 1000]
    accuracies = []
    for n in iterations:
        svm = train_svm(xtrain, ytrain, n)
        results, acc = eval_svm(svm, xtest, ytest, verbose=(n == iterations[-1]))
        print(f"{n:4d} itérations : accuracy {acc:.2%}", flush=True)
        accuracies.append(100 * acc)
    plot_iterations(iterations, accuracies)

    # Résultats du dernier modèle entraîné (1000 itérations).
    test_images = xtest.reshape(xtest.shape[0], w, h)
    show_random_result(test_images, ytest, 5, 10, results,
                       f"SVM RBF · 50 images de test au hasard · accuracy {acc:.2%}")

    # Uniquement les chiffres mal prédits.
    pred_err = np.where(ytest != results)[0]
    show_random_result(test_images[pred_err], ytest[pred_err], 5, 10, results[pred_err],
                       f"SVM RBF · uniquement des erreurs ({len(pred_err)} sur {len(ytest)})")
