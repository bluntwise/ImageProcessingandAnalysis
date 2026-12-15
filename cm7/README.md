# CM7 — Réseau de neurones (ANN) sur MNIST

Depuis la racine du dépôt, avec le venv du cours.

```bash
.venv/bin/python cm7/mnist.py
```

## Schéma du modèle

```mermaid
flowchart LR
    IMG["Image 28 × 28"] -->|"aplatir, diviser par 255"| E

    subgraph ANN["Réseau de neurones"]
        E["Entrée<br/>784 valeurs<br/>(une par pixel)"]
        C["Couche cachée<br/>64 neurones<br/>sigmoïde"]
        S["Sortie<br/>10 neurones<br/>(un par chiffre)"]
        E -->|"50 240 paramètres"| C
        C -->|"650 paramètres"| S
    end

    S -->|"score le plus élevé"| P["Chiffre prédit<br/>0 à 9"]
```

Chaque neurone est relié à toutes les valeurs de la couche précédente. Il a un poids par liaison, plus un biais :

- couche cachée : (784 + 1) × 64 = 50 240
- sortie : (64 + 1) × 10 = 650
- total : 50 890 paramètres à apprendre

## Comment ça marche

**But** : donner au programme l'image d'un chiffre manuscrit et obtenir le chiffre, de 0 à 9.

1. **Charger les données.** MNIST contient 60 000 images pour apprendre et 10 000 pour tester. La bonne réponse est connue pour chacune.
2. **Préparer les images.** Le réseau attend une liste de nombres : l'image de 28 × 28 pixels devient une ligne de 784 valeurs. Elles sont divisées par 255 pour aller de 0 à 1. Avec des valeurs trop grandes, la sigmoïde sature et le réseau apprend mal.
3. **Préparer les réponses (one-hot).** Le réseau a 10 sorties, donc chaque réponse devient une liste de 10 valeurs, avec un 1 à la position du chiffre. Par exemple, 3 devient `[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]`.
4. **Créer le réseau.** Chaque neurone multiplie ses entrées par ses poids, additionne le tout avec son biais, puis applique la sigmoïde. Cette fonction en forme de S permet au réseau d'apprendre autre chose qu'une simple combinaison linéaire des pixels.
5. **Entraîner.** Au départ, les poids sont aléatoires. Le réseau prédit, compare avec la bonne réponse, puis corrige ses poids pour réduire l'erreur : c'est la rétropropagation. Il s'arrête après 100 itérations, ou avant si l'erreur varie de moins de 0,0001.
6. **Évaluer.** Le réseau prédit les 10 000 images de test, qu'il n'a jamais vues. Le chiffre prédit est la sortie au score le plus élevé. L'accuracy est la part de bonnes réponses.
7. **Enregistrer.** Les poids appris sont écrits dans un fichier XML, pour réutiliser le réseau sans refaire l'entraînement.

Dans la matrice de confusion, une ligne correspond au vrai chiffre et une colonne au chiffre prédit. Les bonnes réponses sont sur la diagonale. Par exemple, 42 images de 9 ont été prises pour des 4.

Avec le KNN du CM6, il n'y avait pas de poids à apprendre : chaque image était comparée à toutes les images d'entraînement. Ici, l'entraînement est long, mais la prédiction n'utilise ensuite que les poids.

## Résultats

Sur les 60 000 images d'entraînement, le calcul prend environ une minute et donne 93,0 % de bonnes réponses sur les 10 000 images de test.

Le script ouvre deux fenêtres : 50 prédictions au hasard, puis toutes les erreurs, triées par vrai chiffre. Dans la seconde, les flèches gauche et droite changent de page. Au-dessus de chaque image : le vrai chiffre, puis la prédiction entre parenthèses.

## Modèle enregistré

Chaque entraînement réussi enregistre le réseau dans `cm7/res/mnist_ann_784_64_10.xml` et remplace le précédent, même après un essai rapide. Pour le réutiliser sans réentraîner :

```bash
.venv/bin/python cm7/mnist.py --load
```

## Options

- `--activation` : `identity`, `sigmoid` (défaut), `gaussian`, `relu` ou `leakyrelu`
- `--iterations` : nombre maximal d'itérations
- `--samples` : nombre d'images d'entraînement, pour un essai rapide
- `--load` : charger le modèle enregistré au lieu d'entraîner (ignore les options d'entraînement)
- `--no-show` : ne pas ouvrir de fenêtre

Lors d'essais sur 5 000 images et 20 itérations, `identity`, `relu` et `leakyrelu` ont divergé (sorties NaN). `gaussian` a atteint 23 %, contre 88 % pour `sigmoid`.
