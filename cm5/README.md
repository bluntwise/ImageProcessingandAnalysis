# CM5 — K-means, quantification et MNIST

Depuis la racine du dépôt, avec le venv du cours.

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python cm5/main.py
.venv/bin/python cm5/quantization.py
.venv/bin/python cm5/mnist.py
```

## Points en 2D

`main.py` génère 600 points avec `make_blobs`, puis applique `cv2.kmeans` avec deux centroïdes initialisés aléatoirement. La figure compare les plafonds de 1 et 4 itérations avec les critères de convergence du poly, soit 100 itérations au maximum et un seuil de 1,0. L’inertie est la somme des distances au carré entre chaque point et le centroïde qui lui est attribué.

## Quantification des couleurs

`quantization.py` compte les couleurs distinctes avec `np.unique`, puis remplace chaque pixel par la couleur moyenne de son groupe. La fleur est comparée pour k = 32, 16 et 8. La roue générée par le script est comparée pour k = 8, 6 et 3. Son fond blanc compte dans la palette. Un chemin d’image peut remplacer la fleur.

```bash
.venv/bin/python cm5/quantization.py cm4/img/william.jpg
```

## Chiffres manuscrits

`mnist.py` télécharge l’archive MNIST utilisée par Keras au premier lancement. Le script charge les 60 000 images d’entraînement et les 10 000 images de test. La première figure montre dix exemples aléatoires par chiffre, sélectionnés à l’aide des étiquettes. K-means utilise uniquement les pixels des images d’entraînement, avec dix initialisations aléatoires et dix itérations maximum par essai. La seconde figure montre les dix centroïdes sur une ligne. Plusieurs centroïdes peuvent ressembler au même chiffre. [Jeu de données MNIST](https://keras.io/api/datasets/mnist/)

Chaque script accepte `--output` pour enregistrer la figure sans ouvrir de fenêtre. Pour MNIST, la grille d’exemples est enregistrée dans un deuxième fichier portant le suffixe `-examples`.

```bash
.venv/bin/python cm5/main.py --output cm5-kmeans.png
.venv/bin/python cm5/mnist.py --output cm5-mnist.png
```
