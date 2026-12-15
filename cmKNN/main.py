import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from common.data import load_data
from common.knn import evaluate_k_values, predict, print_report, train_knn
from common.plots import plot_accuracies, plot_steps, sample_cluster

PLOTS = ('cluster', 'steps', 'accuracy')


def parse_args():
    parser = argparse.ArgumentParser(description='Classification KNN sur des points 2D.')
    parser.add_argument('--plot', nargs='+', choices=PLOTS, default=PLOTS, help='figures à afficher (toutes par défaut)')
    parser.add_argument('--k', type=int, default=5, help='nombre de voisins pour le rapport et la figure steps (défaut : 5)')
    parser.add_argument('--k-max', type=int, default=100, help='plus grand k testé pour la figure accuracy (défaut : 100)')
    parser.add_argument('--output', type=Path, help='dossier où enregistrer les figures, sans ouvrir de fenêtre')
    return parser, parser.parse_args()


def main():
    parser, args = parse_args()
    X, y, X_train, X_test, y_train, y_test = load_data()
    for name, value in (('--k', args.k), ('--k-max', args.k_max)):
        if not 1 <= value <= len(X_train):
            parser.error(f'{name} doit être compris entre 1 et {len(X_train)}')

    print('X_train: ' + str(X_train.shape))
    print('y_train: ' + str(y_train.shape))
    print('X_test: ' + str(X_test.shape))
    print('y_test: ' + str(y_test.shape))

    knn = train_knn(X_train, y_train)
    res_test = predict(knn, X_test, args.k)
    print(f'\nRésultats sur le testing set (k = {args.k})')
    print_report(y_test, res_test)

    figures = {}

    if 'cluster' in args.plot:
        figures['cluster'] = sample_cluster(X, y)

    if 'steps' in args.plot:
        figures['steps'] = plot_steps([
            ('1. Tous les points', X, y),
            ("2. Points d'entraînement", X_train, y_train),
            ('3. Points de test (vraies classes)', X_test, y_test),
            (f'4. Points de test (classes prédites, k = {args.k})', X_test, res_test),
        ])

    if 'accuracy' in args.plot:
        k_values = range(1, args.k_max + 1)
        train_accuracies = evaluate_k_values(knn, X_train, y_train, k_values)
        test_accuracies = evaluate_k_values(knn, X_test, y_test, k_values)
        for k, train_accuracy, test_accuracy in zip(k_values, train_accuracies, test_accuracies):
            print(f'k = {k:3d} | train: {train_accuracy:.4f} | test: {test_accuracy:.4f}')
        figures['accuracy'] = plot_accuracies(k_values, train_accuracies, test_accuracies)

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
