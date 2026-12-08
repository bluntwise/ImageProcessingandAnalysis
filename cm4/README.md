# CM4 — Détourage et effets de fond

Depuis la racine du dépôt, avec l’environnement OpenCV existant.

```bash
.venv/bin/python cm4/cm4.py contour
.venv/bin/python cm4/cm4.py hsv
.venv/bin/python cm4/cm4.py mask cm3/imgs/flower.png --mask cm3/imgs/mask.png
.venv/bin/python cm4/cm4.py blur cm3/imgs/flower.png --mask cm3/imgs/mask.png --output fond-flou.png
```

Le masque chargé doit avoir les mêmes dimensions que l’image et représenter le sujet en blanc. Dans la fenêtre **Mask**, le blanc indique le fond. Le mode **blur** permet de choisir le flou gaussien ou médian et de passer le fond en niveaux de gris. Appuyer sur **S** pour enregistrer le résultat et sur **Échap** pour fermer les fenêtres.

## Segmentation PixelLib

Le mode **ml** fonctionne dans un environnement Python 3.11 séparé. Pour le recréer avec `uv`, depuis la racine.

```bash
uv venv --python 3.11 cm4/.venv
uv pip install --python cm4/.venv/bin/python 'tensorflow==2.15.1' 'pixellib==0.7.1' 'numpy<2' 'opencv-python==4.11.0.86'
cm4/.venv/bin/python cm4/setup_ml.py
cm4/.venv/bin/python cm4/cm4.py ml
```

Le script de configuration adapte les imports Keras de PixelLib 0.7.1, normalise la lecture des images en RGB et télécharge les [poids DeepLabv3+ de PixelLib](https://github.com/ayoolaolafenwa/PixelLib/releases/tag/1.1) dans le cache utilisateur.

Les quatre fenêtres correspondent aux appels du poly. **Remove Background** utilise `color_bg(..., colors=(0, 0, 0))`, **Gray Background** utilise `gray_bg(...)`, **Blur Background** utilise `blur_bg(..., low=True)` et **Change Background** utilise `change_bg_img(...)`. **S** enregistre le résultat de **Change Background**.

La démo utilise une photo de basket du dépôt. Pour changer les images, passer le chemin du sujet après `ml` et le nouveau fond avec `--background`.
