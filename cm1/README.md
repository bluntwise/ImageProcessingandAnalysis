# TP Image Processing (OpenCV)

Scripts de traitement d'image avec OpenCV : affichage, niveaux de gris, vidéo, webcam et fusion (blend) de deux images.

## Prérequis

- Python 3.12
- `opencv-python` et `numpy`

L'environnement virtuel `.venv` est dans `cm1/`. Pour le recréer, depuis `cm1/` :

```bash
python3 -m venv .venv
.venv/bin/pip install opencv-python numpy matplotlib
```

## Lancement

Depuis `cm1/` :

```bash
.venv/bin/python src/main.py
```

Ou en activant le venv :

```bash
source .venv/bin/activate
python src/main.py
```

Les chemins vers `img/` sont calculés à partir de l'emplacement des scripts : ils marchent quel que soit le dossier de lancement.

## `main.py background` — suppression interactive du fond

`python src/main.py background` charge `img/bird.png`. On peut aussi passer le chemin d'une autre image après `background`.

Les six curseurs de la fenêtre **Parameters** définissent les seuils minimum et maximum de teinte, saturation et valeur des pixels à retirer. Les valeurs initiales ciblent le fond blanc de `bird.png`. Une ouverture et une fermeture morphologiques nettoient le masque. Les fenêtres **Mask** et **Background Removed** se mettent à jour côte à côte. Appuyer sur **Échap** pour quitter.

Dans **Mask**, le blanc indique le fond retiré et le noir les pixels conservés.

## `main.py` : comparaison des blends (mode par défaut)

`python src/main.py` ouvre une fenêtre « Compare blends » avec 3 panneaux côte à côte : `blend` (alpha), le masque HSV, et `blend_with_mask`.

- **Alpha** : poids de la bouteille dans `blend`.
- **H min / H max / S min / V min** : plage de couleur retirée par `remove_bg_by_color`. Par défaut, le jaune/orange de la bouteille (H 10–35, S et V ≥ 80).
- Touche **`q`** ou la croix : quitte et enregistre `img/comparison.jpg`.

## `main.py mask` : blend avec masque

`python src/main.py mask` retire le fond blanc de l'image 2 (HSV entre `(0, 0, 200)` et `(180, 30, 255)`) et la colle sur l'image 1. Fenêtres : les 2 originaux, le masque, son inverse, le fond troué et le résultat. N'importe quelle touche ferme tout.

## `main.py blend` : fusion simple de deux images

`python src/main.py blend` ouvre une fenêtre « Blend two images » qui mélange `img/william.jpg` et `img/bus_fight_frame.jpg`.

- Slider **Alpha** (0 à 100) : poids de la première image (0 = seulement la 2e, 100 = seulement la 1re).
- Touche **`q`** : quitte et enregistre le résultat dans `img/blended_image.jpg`.

Remarques :
- Fermer la fenêtre avec la croix ne quitte pas le programme : utiliser `q`.
- La 2e image est redimensionnée à la taille de la 1re, sans garder ses proportions.

## Exercices

Scripts autonomes dans `src/exercises/`, à lancer avec `python src/exercises/<script>.py`.

| Script | Rôle | Quitter |
|---|---|---|
| `convert_bgr2gray.py` | Conversion BGR vers gris, affiche les dimensions | n'importe quelle touche |
| `display_webcam.py` | Affiche la webcam (640×480) | `q` |

Sur macOS, `display_webcam.py` demande l'autorisation d'accès à la caméra pour le terminal.

## Structure

```
ImageProcessingandAnalysis/
└── cm1/
    ├── .venv/                    # environnement virtuel
    ├── README.md
    ├── img/                      # images et vidéo de test (blended_image.jpg y est enregistré)
    └── src/
        ├── main.py               # point d'entrée : blend de deux images
        ├── utils/
        │   ├── __init__.py
        │   └── ImageProcessing.py  # classe ImageProcessing : crop, rotate, contraste/luminosité, HSV, blend
        └── exercises/
            ├── convert_bgr2gray.py
            └── display_webcam.py
```
