# CM 2 : Morphological Image Processing (OpenCV)

Code du 2e poly de CM. Indépendant de `../cm1/` (ancien poly) : venv, images et code séparés.

## Prérequis

L'environnement virtuel `.venv` est dans `cm2/`. Pour le recréer, depuis `cm2/` :

```bash
python3 -m venv .venv
.venv/bin/pip install opencv-python numpy matplotlib
```

## Lancement

Depuis `cm2/` :

```bash
.venv/bin/python src/main.py
```

Les chemins vers `img/` sont calculés à partir de l'emplacement du script : ils marchent quel que soit le dossier de lancement.

## `canny_edge_detection`

Fenêtres « Original », « Gray » et « Canny ». La fenêtre « Canny » a deux sliders, Lower et Upper (0 à 500).

- `s` enregistre `img/canny.png`
- `Echap` quitte

L'image utilisée est définie en haut de `src/main.py` (`IMAGE`). Le poly utilise `flower001.jpg` : la mettre dans `img/` et changer `IMAGE`. En attendant, c'est `william.jpg`.

## `dilation_erosion`

Canny (290, 475), puis dilatation 3x3 dans une 1re fenêtre. `Echap` passe à l'érosion 3x3 du résultat. `s` enregistre `img/dilation.png` ou `img/erosion.png`.

## `shape_detection` (lancé par défaut)

Reconnaît triangle, carré, rectangle, pentagone, hexagone et cercle dans `img/image.png` (`SHAPES_IMAGE` en haut de `src/shapes.py`). Affiche les étapes (Gray, Blur, Canny, Dilated), les contours, puis les formes avec aire et périmètre. Une touche ferme tout.

Dans `src/main.py`, le `__main__` lance `shape_detection()` ; les autres fonctions sont en commentaire.

## Structure

```
cm2/
├── .venv/
├── README.md
├── CLAUDE.md        # contexte pour agents IA (AGENTS.md, GEMINI.md -> liens)
├── img/
│   ├── william.jpg  # image temporaire, en attendant flower001.jpg
│   └── shapes.png   # formes générées, en attendant shapes_002.jpg
└── src/
    ├── main.py      # canny, dilatation/érosion ; point d'entrée
    ├── shapes.py    # find_contours, find_shapes, shape_detection
    └── common/
        └── Detector.py  # classe ShapeDetector
```
