# CM 3 : détection de couleurs en HSV (OpenCV)

## Prérequis

L'environnement virtuel `.venv` est dans `cm3/`. Pour le recréer, depuis `cm3/` :

```bash
python3 -m venv .venv
.venv/bin/pip install -r ../requirements.txt
```

## Lancement

Depuis `cm3/` :

```bash
.venv/bin/python main.py
```

## `main.py` : masque du rouge

Convertit `imgs/gta6.png` en HSV et garde les pixels rouges. Dans OpenCV, la teinte H va de 0 à 179 et le rouge est à cheval sur les deux bouts : il faut donc deux masques, réunis avec `bitwise_or`.

| Masque | H | S | V |
|--------|---|---|---|
| `mask1` (`Red_2`) | 167–180 | 90–255 | 100–255 |
| `mask2` (`Red_1`) | 0–10 | 90–255 | 100–255 |

Les plages viennent de `ColorDetector`. Le script affiche aussi, pour chaque plage, le nombre de pixels et la couleur HSV moyenne, puis écrit sur le résultat le nom de la plage la plus grande. Les deux plages sont analysées séparément : la moyenne de H sur le masque réuni tomberait vers 60 (vert).

Trois fenêtres s'ouvrent : Original, Masque, Resultat. Une touche les ferme. Le script enregistre aussi `imgs/mask.png` et `imgs/result.png`.

## `common/Detector.py` : classe `ColorDetector`

```python
from common.Detector import ColorDetector

detector = ColorDetector()
label, mean = detector.get_color_label(hsv, mask)
```

`get_color_label` calcule la couleur HSV moyenne de la zone blanche du masque, puis renvoie le nom de la plage qui la contient (`"Unknown"` sinon) et cette moyenne.

| Couleur | H |
|---------|---|
| Red_1 | 0–10 |
| Yellow | 11–35 |
| Green | 36–70 |
| Cyan | 71–100 |
| Blue | 101–120 |
| Violet | 121–130 |
| Magenta | 131–159 |
| Pink | 161–166 |
| Red_2 | 167–180 |

Pour toutes les couleurs : S ≥ 90 et V ≥ 100. Une couleur trop grise ou trop sombre donne `"Unknown"`.
