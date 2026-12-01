# Image Processing and Analysis

Code des CM du cours « Image Processing and Analysis » (ENSSAT, 3e année), en Python avec OpenCV.

## Contenu

| Dossier | Sujet |
|---------|-------|
| [`cm1/`](cm1/) | Bases d'OpenCV : affichage, niveaux de gris, histogrammes, vidéo, webcam, fusion (blend) d'images |
| [`cm2/`](cm2/) | Morphological Image Processing : Canny, dilatation, érosion, détection de formes |
| [`cm3/`](cm3/) | Détection de couleurs en HSV : masques, classe `ColorDetector` |

Chaque CM est indépendant, avec son propre environnement virtuel et son README.

## Installation

Les dépendances de tous les CM sont dans `requirements.txt`. Pour créer le venv d'un CM, depuis son dossier (exemple avec `cm3/`) :

```bash
cd cm3
python3 -m venv .venv
.venv/bin/pip install -r ../requirements.txt
```

Sur macOS avec le Python de Homebrew, `pip install` hors d'un venv est refusé (`externally-managed-environment`) : il faut passer par le venv.

## Lancement

Les commandes exactes sont dans le README de chaque CM. Les scripts ouvrent des fenêtres OpenCV : appuyer sur une touche pour les fermer.
