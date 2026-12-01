# Contexte projet pour agents IA (Claude, Codex, Gemini)

TP de traitement d'image (ENSSAT 3A, cours « Image Processing and Analysis »), 2e poly de CM : Morphological Image Processing, avec OpenCV en Python.
L'utilisateur est étudiant et francophone : répondre en français, commentaires de code en français.

`AGENTS.md` (Codex) et `GEMINI.md` (Gemini) sont des liens symboliques vers ce fichier : ne modifier que `CLAUDE.md`.

Ce dossier est indépendant de `../cm1/` (ancien poly, mis de côté) : ne rien importer ni lire depuis `cm1/`, ne pas le modifier sauf demande.

## Environnement

- Python 3.15 dans `cm2/.venv` (venv local, pas de `requirements.txt`).
- Dépendances : `opencv-python` 5.1, `numpy` 2.5, `matplotlib` 3.11.
- macOS. Les scripts ouvrent des fenêtres OpenCV (`cv2.imshow`) : ils bloquent jusqu'à une touche.
- Recréer le venv depuis `cm2/` : `python3 -m venv .venv && .venv/bin/pip install opencv-python numpy matplotlib`

## Lancer

Depuis `cm2/` :

```bash
.venv/bin/python src/main.py
```

Pour tester sans bloquer (pas de clavier pour un agent) : `timeout 5 .venv/bin/python src/main.py`.
Code 124 = la fenêtre était ouverte et attendait, donc pas de crash. Un traceback = vrai problème.
Lancé par un agent, `waitKey` a parfois rendu la main tout de suite (code 0, sans traceback) : relancer avant de conclure.
Pour vérifier un rendu, écrire l'image avec `cv2.imwrite` dans un dossier temporaire et la regarder, plutôt que d'ouvrir des fenêtres.

## Structure

```
cm2/
├── CLAUDE.md        # ce fichier (AGENTS.md, GEMINI.md -> liens)
├── README.md        # doc utilisateur
├── .venv/
├── img/             # images du poly, sorties enregistrées ici
│   ├── william.jpg  # bouteille de whisky 288x576, temporaire en attendant flower001.jpg
│   ├── shapes.png   # 6 formes pleines sur fond blanc 1000x620, générées par Claude
│   └── image.png    # image de l'utilisateur 630x562 : triangle, rectangle, carré, cercle (tournés) ; utilisée par shape_detection
└── src/
    ├── main.py      # point d'entrée
    ├── shapes.py    # détection de formes
    └── common/
        ├── __init__.py
        └── Detector.py  # classe ShapeDetector (le poly importe `from common.Detector import ShapeDetector`)
```

## Conventions importantes

- **Code du poly** : l'utilisateur colle du code issu d'un PDF/OCR, plein de fautes (`p/t.show/)`, `OxFF`, `nathing`, guillemets manquants). Le corriger, le mettre en forme et lister les corrections.
- **Chemins** : le poly écrit `./res/...` ou `C:/temp/...`. Remplacer par `IMG_DIR = Path(__file__).resolve().parent.parent / "img"` (depuis `src/main.py`).
- **Couleurs** en BGR (convention OpenCV), coordonnées `(x, y)`, origine en haut à gauche.
- Vérifier que `cv2.imread` ne renvoie pas `None` (sinon `SystemExit` avec un message clair).
- Une seule boucle bloquante (`while True` + `waitKey`) à la fois : les fonctions appelées après dans `__main__` ne s'exécutent qu'à sa fermeture.
- L'utilisateur modifie souvent les fichiers entre deux demandes : relire avant d'éditer, ne pas écraser ses changements.

## `src/main.py`

- `canny_edge_detection()` : `cv2.Canny` sur l'image en gris, sliders Lower/Upper (0–500, défaut 100/200) dans la fenêtre « Canny ». `s` enregistre `img/canny.png`, `Echap` quitte.
- `dilation(image, ksize)` / `erosion(image, ksize)` : noyau `np.ones(ksize)`, 1 itération, chacune avec sa boucle bloquante (`wait_and_save`, `Echap` continue, `s` enregistre dans `img/`).
- `dilation_erosion()` : Canny (290, 475) sur le gris, puis dilatation 3x3, puis érosion 3x3 du résultat (= fermeture).
- `IMAGE` (en haut du fichier) : image utilisée. `william.jpg` en attendant `flower001.jpg` du poly.

**État actuel du `__main__`** : lance `shape_detection()`. `canny_edge_detection()` et `dilation_erosion()` sont en commentaire.

## `src/shapes.py` et `src/common/Detector.py`

- `shape_detection()` : `pre_processing` (gris, flou 5x5, Canny 50/150, dilatation 3x3), `findContours` en `RETR_EXTERNAL`, puis `find_shapes` écrit nom, aire, périmètre sur fond blanc. `waitKey(0)`.
- `ShapeDetector.detect` : `approxPolyDP` à 2 % du périmètre, nombre de sommets -> nom (`self.shapes`). 4 sommets : carré si ratio w/h dans ]0.95, 1.05[, sinon rectangle. Cercle = 8 sommets.
- `pre_processing` n'est **pas** dans le poly : écrite par Claude.
- Corrections faites par rapport au poly : `get_shape` n'avait pas de `return` ; `drawContours` doit recevoir `[contour]` et l'index `-1` ; `get_center` protégé contre `m00 == 0` ; dans dilation/erosion le poly enregistrait `canny` (variable inexistante dans la fonction).
