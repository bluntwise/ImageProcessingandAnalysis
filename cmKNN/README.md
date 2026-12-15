# CM KNN — Classification par les plus proches voisins

Depuis la racine du dépôt, avec le venv du cours.

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python cmKNN/main.py
```

Sans option, le script ouvre les trois figures. Fermer toutes les fenêtres pour terminer le script.

## Options

| Option | Rôle | Défaut |
|---|---|---|
| `--plot` | Figures à afficher : `cluster`, `steps`, `accuracy` (une ou plusieurs) | toutes |
| `--k` | Nombre de voisins utilisé dans le rapport et la figure `steps` | 5 |
| `--k-max` | Plus grand k testé dans la figure `accuracy` | 100 |
| `--output` | Dossier où enregistrer les figures en PNG, sans ouvrir de fenêtre | aucun |
| `--help` | Affiche l'aide | |

`--k` et `--k-max` acceptent une valeur de 1 à 640, le nombre de points d'entraînement.

## Figures

- `cluster` : les 800 points générés, avec un marqueur par classe.
- `steps` : tous les points, les points d'entraînement, les points de test avec leurs vraies classes, puis avec les classes prédites.
- `accuracy` : l'accuracy sur le training set et le testing set pour chaque k. Les valeurs sont aussi affichées dans le terminal.

## Rapport

Le terminal affiche toujours les résultats sur le testing set pour `--k` :

- `Accuracy Score` : part de bonnes prédictions.
- `Confusion Matrix` : vraies classes en lignes, classes prédites en colonnes. La diagonale compte les bonnes prédictions.
- `Classification Report` : précision, rappel et F1-score de chaque classe. `support` est le nombre de points de la classe.

## Exemples

```bash
.venv/bin/python cmKNN/main.py --plot cluster
.venv/bin/python cmKNN/main.py --plot steps --k 15
.venv/bin/python cmKNN/main.py --plot accuracy --k-max 200
.venv/bin/python cmKNN/main.py --plot steps accuracy
.venv/bin/python cmKNN/main.py --output figures-knn
```

## Chiffres manuscrits (MNIST)

`mnist.py` reconnaît des chiffres manuscrits avec le même KNN. Chaque image de 28 × 28 pixels devient un point à 784 dimensions. Le jeu de données est téléchargé au premier lancement s'il n'est pas déjà dans `~/.keras/datasets`.

```bash
.venv/bin/python cmKNN/mnist.py
.venv/bin/python cmKNN/mnist.py --train-size 5000 --test-size 1000
.venv/bin/python cmKNN/mnist.py --k 3 --output figures-mnist
```

| Option | Rôle | Défaut |
|---|---|---|
| `--k` | Nombre de voisins | 5 |
| `--train-size` | Nombre d'images d'entraînement | 60000 |
| `--test-size` | Nombre d'images de test | 10000 |
| `--output` | Dossier où enregistrer les figures en PNG, sans ouvrir de fenêtre | aucun |

Le script affiche le rapport dans le terminal et trois figures : des exemples aléatoires par chiffre, des résultats aléatoires sur le test (vrai label en vert, prédiction entre parenthèses en rouge) et les premières erreurs.

## Fichiers

- `main.py` : points 2D, options et enchaînement des étapes.
- `mnist.py` : reconnaissance des chiffres MNIST.
- `common/data.py` : génération des points, séparation train/test et chargement de MNIST.
- `common/knn.py` : entraînement, prédiction, accuracy pour chaque k et rapport.
- `common/plots.py` : figures.
