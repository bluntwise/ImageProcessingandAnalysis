import matplotlib.pyplot as plt

from common.data import load_data
from common.knn import evaluate_k_values, predict, train_knn
from common.plots import plot_accuracies, plot_steps, sample_cluster

K = 5
K_VALUES = range(1, 101)


def main():
    X, y, X_train, X_test, y_train, y_test = load_data()
    print('X_train: ' + str(X_train.shape))
    print('y_train: ' + str(y_train.shape))
    print('X_test: ' + str(X_test.shape))
    print('y_test: ' + str(y_test.shape))

    knn = train_knn(X_train, y_train)

    train_accuracies = evaluate_k_values(knn, X_train, y_train, K_VALUES)
    test_accuracies = evaluate_k_values(knn, X_test, y_test, K_VALUES)
    for k, train_accuracy, test_accuracy in zip(K_VALUES, train_accuracies, test_accuracies):
        print(f'k = {k:3d} | train: {train_accuracy:.4f} | test: {test_accuracy:.4f}')

    sample_cluster(X, y)
    plot_steps([
        ('1. Tous les points', X, y),
        ("2. Points d'entraînement", X_train, y_train),
        ('3. Points de test (vraies classes)', X_test, y_test),
        (f'4. Points de test (classes prédites, k = {K})', X_test, predict(knn, X_test, K)),
    ])
    plot_accuracies(K_VALUES, train_accuracies, test_accuracies)
    plt.show()


if __name__ == '__main__':
    main()
