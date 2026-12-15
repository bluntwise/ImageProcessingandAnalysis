import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


X, y = make_blobs(n_samples=800, centers=2, cluster_std=6.8, random_state=2)
X = X.astype(np.float32)
y = y.astype(np.int32)

X_train, X_test, ytrain, ytest = train_test_split(X, y, test_size=0.2, random_state=1)

print('X Train' + str(X_train.shape))
print('y Train' + str(ytrain.shape))
print('X Test' + str(X_test.shape))
print('y Test' + str(ytest.shape))

knn = cv2.ml.KNearest_create()
knn.train(X_train, cv2.ml.ROW_SAMPLE, ytrain)

def plot_dataset(X, y):
    A = X[y == 0]
    B = X[y == 1]

    plt.figure(figsize=(8, 5))
    plt.scatter(A[:, 0], A[:, 1], s=20, marker="o", c='tab:olive', label='Classe 0')
    plt.scatter(B[:, 0], B[:, 1], s=20, marker="x", c='tab:cyan', label='Classe 1')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.legend()
    plt.show()


def eval_for_one_k(k, verbose=False):
    ret, result, neighbor, dist = knn.findNearest(X_test, k)
    acc = accuracy_score(ytest, result.ravel())
    conf = confusion_matrix(ytest, result)
    class_rep = classification_report(ytest, result)

    if verbose:
        print('Accuracy ' + str(acc))
        print('Confusion Matrix: ', conf)

    return result, acc, conf, class_rep


def plot_k_range(k_values):
    accuracies = [eval_for_one_k(k)[1] for k in k_values]
    best = int(np.argmax(accuracies))
    best_k, best_acc = k_values[best], accuracies[best]
    print(f'Meilleur k : {best_k} (accuracy {best_acc:.3f})')

    plt.figure(figsize=(8, 5))
    plt.plot(k_values, accuracies, marker='o', markersize=4)
    plt.scatter([best_k], [best_acc], s=80, c='tab:red', zorder=3,
                label=f'Meilleur k = {best_k} ({best_acc:.3f})')
    plt.xlabel('k (nombre de voisins)')
    plt.ylabel('Accuracy (test)')
    plt.title('Performance du k-NN selon k')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.show()


eval_for_one_k(5, verbose=True)
plot_dataset(X, y)
plot_k_range(range(1, 100, 2))
