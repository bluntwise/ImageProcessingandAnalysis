# Image Processing and Analysis

Code des CM du cours « Image Processing and Analysis » (ENSSAT, 3e année), en Python avec OpenCV.

## Contenu

| Dossier | Sujet |
|---------|-------|
| [`cm1/`](cm1/) | Bases d'OpenCV : affichage, niveaux de gris, histogrammes, vidéo, webcam, fusion (blend) d'images |
| [`cm2/`](cm2/) | Morphological Image Processing : Canny, dilatation, érosion, détection de formes |
| [`cm3/`](cm3/) | Détection de couleurs en HSV : masques, classe `ColorDetector` |
| [`cm5/`](cm5/) | K-means sur des points en 2D, quantification des couleurs et regroupement MNIST |
| [`cm7/`](cm7/) | Réseau de neurones (ANN) avec `cv2.ml` : classification des chiffres MNIST |
| [`detector/`](detector/) | Détection d'objets HOG + SVM : humains (modèle OpenCV), entraînement pour d'autres classes |

Chaque CM est indépendant, avec son propre environnement virtuel et son README.

## Installation

Les dépendances de tous les CM sont dans `requirements.txt`. Pour créer le venv d'un CM, depuis son dossier (exemple avec `cm3/`) :

```bash
cd cm3
python3 -m venv .venv
.venv/bin/pip install -r ../requirements.txt
```

OpenCV est installé en version **contrib** (`opencv-contrib-python`) : depuis OpenCV 5, le HOG et `cv2.ml` n'existent plus dans `opencv-python`. Les deux paquets sont incompatibles : désinstaller `opencv-python` avant.

Sur macOS avec le Python de Homebrew, `pip install` hors d'un venv est refusé (`externally-managed-environment`) : il faut passer par le venv.

## Lancement

Les commandes exactes sont dans le README de chaque CM. Les scripts ouvrent des fenêtres OpenCV : appuyer sur une touche pour les fermer.
