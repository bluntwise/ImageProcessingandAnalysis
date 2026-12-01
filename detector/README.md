# Détecteur HOG + SVM

Détection d'objets par fenêtre glissante : descripteur HOG (Dalal & Triggs) puis score d'un SVM linéaire. Le même code sert aux humains (modèle pré-entraîné d'OpenCV) et à toute autre classe qu'on entraîne soi-même.

## Prérequis

Depuis OpenCV 5, `HOGDescriptor` et `cv2.ml` sont dans **opencv-contrib-python** (ils ne sont plus dans `opencv-python`). `requirements.txt` installe donc la version contrib. Pour mettre à jour un venv existant :

```bash
.venv/bin/pip uninstall -y opencv-python
.venv/bin/pip install -r requirements.txt
```

## Version simple : `simple_detector.py`

Le code du CM tel quel : `HOGDescriptor` + `getDefaultPeopleDetector`, `detectMultiScale(winStride=(8, 8))`, boîtes `person-1`, `person-2`…

```bash
.venv/bin/python detector/simple_detector.py
```

Affiche `imgs/basketball.png` annotée (une touche pour passer), puis lance la webcam (Échap pour quitter).

## Version optimisée : `human_detector.py`

Même principe que `simple_detector.py` (HOG + SVM « people » d'OpenCV, `detectMultiScale`), mais : niveaux de gris, image réduite à 480 px de large avant détection, padding pour les personnes coupées par le bord, seuil sur le score + NMS (une boîte par personne), et en vidéo une détection une image sur deux avec affichage des FPS. Sur une image 1280x960 : ~10 ms au lieu de ~70 ms. Les réglages sont des constantes en haut du fichier.

```bash
.venv/bin/python detector/human_detector.py              # image de test puis webcam (Échap)
.venv/bin/python detector/human_detector.py photo.jpg    # ou video.mp4, ou 0 pour la webcam
```

## Détecter des humains (`hog.py`)

Depuis la racine du dépôt :

```bash
.venv/bin/python detector/hog.py detect detector/imgs/basketball.png              # image -> basketball_hog.png
.venv/bin/python detector/hog.py detect detector/imgs/basketball.png --threshold 0.5
.venv/bin/python detector/hog.py detect 0                                          # webcam (q / Échap)
.venv/bin/python detector/hog.py detect video.mp4 --width 640                      # vidéo, réduite pour aller plus vite
```

| Option | Rôle |
|--------|------|
| `--threshold` | seuil sur le score SVM : l'augmenter supprime les fausses détections (0.3 à 0.8 en pratique) |
| `--scale` | pas de la pyramide d'échelles (1.05 par défaut ; 1.1 est plus rapide et moins précis) |
| `--width` | redimensionne avant de détecter. Le modèle « people » cherche des personnes d'au moins ~64x128 px |

Les fonctions du CM sont disponibles avec la même interface :

```python
from hog import human_detection, human_detection_from_video

cv2.imshow("Human Detection 1", human_detection(cv2.imread("img.jpg")))
human_detection_from_video()          # webcam, Échap pour quitter
```

## Détecter autre chose

1. **Positifs** : un dossier d'imagettes recadrées sur l'objet, toutes avec les mêmes proportions (au moins quelques centaines).
2. **Négatifs** : un dossier d'images quelconques **sans** l'objet. Le script y découpe des fenêtres au hasard, puis fait une passe de *hard negative mining* : il relance le détecteur sur ces images et réapprend avec ses fausses détections.
3. **Fenêtre** `--win W H` : les proportions de l'objet, en multiples de 8 (personne 64x128, voiture de profil 96x48, visage 64x64…).

```bash
.venv/bin/python detector/hog.py train data/voitures data/fonds -o voiture.npz --win 96 48 --label voiture
.venv/bin/python detector/hog.py detect parking.jpg --model voiture.npz --threshold 0.5
```

En Python :

```python
from hog import HOGDetector, draw

det = HOGDetector((96, 48), label="voiture").train(positifs, negatifs)   # listes d'images BGR
det.save("voiture.npz")
det = HOGDetector.load("voiture.npz")        # ou HOGDetector.people()
dets = det.detect(img, hit_threshold=0.5)    # liste de Detection(x, y, w, h, score, label)
cv2.imshow("res", draw(img, dets))
```

`detect` applique une suppression des non-maxima (`cv2.dnn.NMSBoxes`) : il reste une boîte par objet, triées par score.

## Fichiers

- `simple_detector.py` : version du CM, détection d'humains seulement.
- `human_detector.py` : même détection d'humains, plus rapide et sans boîtes en double.
- `hog.py` : classe `HOGDetector`, fonctions `draw`, `human_detection`, `human_detection_from_video`, et la ligne de commande.
- `imgs/basketball.png` : image de test, tirée des exemples d'OpenCV (`samples/data/basketball1.png`).
