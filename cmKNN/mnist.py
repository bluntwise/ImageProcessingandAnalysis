import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from common.data import flatten_images, load_mnist
from common.knn import predict, print_report, train_knn
from common.plots import show_predictions, show_random_digits, show_random_result


def main():
    parser = argparse.ArgumentParser(description='Reconnaissance de chiffres manuscrits MNIST par KNN.')
    parser.add_argument('--k', type=int, default=5, help='nombre de voisins (défaut : 5)')
    parser.add_argument('--train-size', type=int, default=60000, help="nombre d'images d'entraînement (défaut : 60000)")
    parser.add_argument('--test-size', type=int, default=10000, help="nombre d'images de test (défaut : 10000)")
    parser.add_argument('--output', type=Path, help='dossier où enregistrer les figures, sans ouvrir de fenêtre')
    args = parser.parse_args()

    print('Loading MNIST dataset ...')
    (X_train, y_train), (X_test, y_test) = load_mnist()
    for name, value, maximum in (
        ('--train-size', args.train_size, len(X_train)),
        ('--test-size', args.test_size, len(X_test)),
        ('--k', args.k, args.train_size),
    ):
        if not 1 <= value <= maximum:
            parser.error(f'{name} doit être compris entre 1 et {maximum}')

    print('X_train: ' + str(X_train.shape))
    print('y_train: ' + str(y_train.shape))
    print('X_test: ' + str(X_test.shape))
    print('y_test: ' + str(y_test.shape))

    figures = {'digits': show_random_digits(X_train, y_train, 10, 10)}
    print('The true label is shown in green.')

    X_train, y_train = X_train[:args.train_size], y_train[:args.train_size]
    X_test, y_test = X_test[:args.test_size], y_test[:args.test_size]

    print(f'Reconnaissance de {len(X_test)} images avec {len(X_train)} exemples (k = {args.k}) ...', flush=True)
    knn = train_knn(flatten_images(X_train), y_train.astype(np.float32))
    res_test = predict(knn, flatten_images(X_test), args.k).astype(int)
    print_report(y_test, res_test)

    errors = res_test != y_test
    figures['results'] = show_random_result(X_test, y_test, 10, 10, res_test)
    print('The true label is shown in green, and the predicted value is shown within () in red.')
    figures['errors'] = show_predictions(
        X_test[errors], y_test[errors], res_test[errors], f'Premières erreurs ({errors.sum()} au total)'
    )

    if args.output is None:
        plt.show()
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, fig in figures.items():
            path = args.output / f'{name}.png'
            fig.savefig(path, dpi=150)
            print(f'Figure enregistrée : {path}')


if __name__ == '__main__':
    main()
