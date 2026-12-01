# Contexte projet pour agents IA (Claude, Codex, Gemini)

TP de traitement d'image (ENSSAT 3A, cours « Image Processing and Analysis ») avec OpenCV en Python.
L'utilisateur est étudiant et francophone : répondre en français, commentaires de code en français.

`AGENTS.md` (Codex) et `GEMINI.md` (Gemini) sont des liens symboliques vers ce fichier : ne modifier que `CLAUDE.md`.

## Environnement

- Python 3.15 dans `cm1/.venv` (venv local, pas de `requirements.txt`).
- Dépendances : `opencv-python` 5.1, `numpy` 2.5.
- macOS. Les scripts ouvrent des fenêtres OpenCV (`cv2.imshow`) : ils bloquent jusqu'à une touche.
- Recréer le venv depuis `cm1/` : `python3 -m venv .venv && .venv/bin/pip install opencv-python numpy matplotlib`

## Lancer

Depuis `cm1/` :

```bash
.venv/bin/python src/main.py
```

Pour tester sans bloquer (pas de clavier pour un agent) : `timeout 5 .venv/bin/python src/main.py`.
Code 124 = la fenêtre était ouverte et attendait, donc pas de crash. Un traceback = vrai problème.
Pour vérifier un rendu, écrire l'image avec `cv2.imwrite` dans un dossier temporaire et la regarder, plutôt que d'ouvrir des fenêtres.

## Structure

```
cm1/
├── CLAUDE.md                 # ce fichier (AGENTS.md, GEMINI.md -> liens)
├── README.md                 # doc utilisateur
├── .venv/
├── img/                      # images de test, sorties enregistrées ici
│   ├── william.jpg           # bouteille de whisky, 288x576
│   ├── bus_fight_frame.jpg   # capture vidéo, 720x1096
│   ├── bus_fight.mp4
│   └── bird.png              # en fait un gobelin sur fond blanc pur (S=0, V=255), 720x900, sans canal alpha
└── src/
    ├── main.py               # point d'entrée
    ├── utils/
    │   ├── __init__.py
    │   ├── ImageProcessing.py  # classe ImageProcessing
    │   ├── drawing.py          # fonctions de dessin
    │   └── histogram.py        # histogrammes (plt.hist et cv2.calcHist)
    └── exercises/            # scripts autonomes
        ├── convert_bgr2gray.py
        └── display_webcam.py
```

## Conventions importantes

- **Imports** : `main.py` est lancé comme script, donc `src/` est dans `sys.path`. Importer avec `from utils import ImageProcessing as ImgProc` et `from utils import drawing`. Pas d'import relatif.
- **Chemins** : ne jamais écrire `./img/...`. Résoudre depuis le fichier :
  - dans `src/main.py` : `IMG_DIR = Path(__file__).resolve().parent.parent / "img"`
  - dans `src/exercises/*.py` : `.parent.parent.parent / "img"`
- **Couleurs** en BGR (convention OpenCV), coordonnées `(x, y)`, origine en haut à gauche.
- **HSV OpenCV** : H dans 0–180 (pas 0–360), S et V dans 0–255.
- **Masques** : `uint8` à 3 canaux, valeurs 0 ou 255. Pour les redimensionner, toujours utiliser `interpolation=cv2.INTER_NEAREST` : l'interpolation linéaire crée des valeurs intermédiaires qui cassent `bitwise_and`.
- **Additionner des images** avec `cv2.add` (sature à 255), pas `+` (déborde en uint8).
- L'utilisateur modifie souvent les fichiers entre deux demandes : relire avant d'éditer, ne pas écraser ses changements.

## `utils/ImageProcessing.py` : classe `ImageProcessing(window_name, image_name)`

Charge l'image dans `self.image` (`None` si illisible : vérifier). Chaque méthode prend un `image=None` optionnel, qui vaut `self.image` par défaut, et renvoie une nouvelle image.

| Méthode | Rôle |
|---|---|
| `show_image(title=None, image=None)` | `cv2.imshow` (pas de `waitKey`) |
| `crop(pt_first, pt_second)` | découpe entre 2 coins `(x, y)`, dans n'importe quel ordre |
| `rotate(angle, scale=1.0)` | rotation autour du centre, taille conservée |
| `contrast_brightness(contrast, brightness)` | `addWeighted(image, contrast, 0, 0, brightness)` |
| `hue_saturation_value(h, s, v)` | décale chaque canal HSV |
| `blend(blend, alpha)` | `alpha * self.image + (1 - alpha) * blend`, avec `blend` redimensionné à la taille de l'image |
| `remove_bg_by_color(hsv_lower, hsv_upper)` | renvoie `(bg_removed, mask)`. `mask` = 255 **hors** de la plage HSV (le sujet), 0 dans la plage (le fond), sur 3 canaux |
| `blend_with_mask(blend, mask)` | prend `blend` là où le masque vaut 255, `self.image` ailleurs (redimensionne les 2 avec INTER_NEAREST pour le masque) |
| `perspective_warp(points, width, height)` | redresse un quadrilatère. `points` dans l'ordre **haut-gauche, haut-droite, bas-droite, bas-gauche**, sortie `width x height` |

## `utils/drawing.py` : fonctions de dessin

Elles dessinent **directement sur** `image` (pas de copie, pas de retour) : passer `image.copy()` pour garder l'original. Par défaut : blanc, épaisseur 1, `cv2.LINE_AA`. `thickness=-1` remplit la forme.

- `draw_line(image, start, end, ...)`
- `draw_rectangle(image, top_left, bottom_right, ...)`
- `draw_circle(image, center, radius, ...)`
- `draw_ellipse(image, center, axes, angle, start_angle, end_angle, ...)`
- `draw_polylines(image, points, is_closed=True, ...)` : accepte une simple liste `[(x, y), ...]`, convertie en int32 `(N, 1, 2)` dans la fonction.
- `draw_text(image, text, org, font_scale=1, ..., font_face=cv2.FONT_HERSHEY_COMPLEX)` : `org` = coin bas-gauche du texte.

## `src/main.py`

Fonctions :

- `blendTwoImages(path1, path2)` : fenêtre avec un slider Alpha. `q` enregistre `img/blended_image.jpg` et quitte.
- `blendTwoImagesWithMask(imageFile1, imageFile2)` : colle le sujet de l'image 2 (fond blanc retiré avec HSV `(0, 0, 200)`–`(180, 30, 255)`) sur l'image 1. Affiche 7 fenêtres réduites à 450 px de haut, rangées en grille de 4 colonnes par une fonction locale `show()`. Étapes : `blend = bitwise_and(img2, mask)`, `fond = bitwise_and(img1, 255 - mask)`, `result = cv2.add(blend, fond)`. Une touche ferme tout.
- `compareBlends(path1, path2)` : une fenêtre `blend | mask | blend_with_mask` avec sliders Alpha, H min, H max, S min, V min. `q` ou la croix enregistre `img/comparison.jpg`.
- `change_*` : callbacks de trackbars (globals) des exercices précédents.

**État actuel du `__main__`** : lance seulement `blendTwoImagesWithMask(bus_fight_frame.jpg, bird.png)`. L'ancien choix de mode par argument (`blend`, `mask`, comparaison par défaut) est en commentaire juste en dessous, à décommenter si besoin. Le README décrit encore ces modes.

## Exercices (`src/exercises/`)

- `convert_bgr2gray.py` : BGR vers gris, affiche les dimensions. Une touche quitte.
- `display_webcam.py` : webcam 640x480, `q` quitte. Sur macOS, le terminal doit avoir l'accès caméra.

## Valeurs HSV trouvées

- Fond blanc de `bird.png` : `(0, 0, 200)`–`(180, 30, 255)`. Contour propre, ~280 px de trous dans le sujet. `(0, 0, 255)`–`(0, 0, 255)` (blanc pur seul) laisse un liseré blanc d'anticrénelage.
- Jaune/orange de `william.jpg` : `(10, 80, 80)`–`(35, 255, 255)`.

## Points connus

- Dans `blendTwoImages`, fermer avec la croix ne quitte pas (seul `q` marche). `compareBlends` gère la croix via `cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE)`.
- `blend` et `blend_with_mask` étirent l'image 2 à la taille de l'image 1 sans garder ses proportions.
- `bird.png` contient un filigrane « dreamstime » presque blanc, partiellement retiré par le masque.
- `script_img_processing.py` et `load_display_videos.py` existaient avant la réorganisation et ont été supprimés par l'utilisateur.
- Lancé par un agent, `waitKey(0)` a parfois rendu la main tout de suite (code 0, sans traceback). Ce n'est pas reproduit à chaque fois, et c'est probablement lié à l'absence de clavier.
