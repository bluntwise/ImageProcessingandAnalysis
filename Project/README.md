# Project

Une fenêtre regroupe les exercices des CM1 à CM3 et les détecteurs du dépôt.

Depuis la racine du dépôt, avec l’environnement existant et un Python qui inclut Tkinter.

```bash
.venv/bin/python Project/main.py
```

Le menu change de traitement. **Démo** charge une image adaptée au mode. **Ouvrir…** accepte une image ou une vidéo et **Webcam** utilise la caméra par défaut. **Arrêter** ou **Échap** fige la dernière image vidéo. **Exporter…** enregistre le résultat affiché en PNG.

| Mode | Aperçus et réglages |
|---|---|
| Fond HSV | Six seuils et masque nettoyé. Le fond à retirer apparaît en blanc. |
| Gris et histogramme | Conversion en gris et histogramme des intensités. |
| Corrections et filtres | Luminosité, contraste, HSV, rotation, flous gaussien et médian. |
| Fusion | Deux images, opacité et option pour appliquer les seuils du mode Fond HSV. |
| Perspective | Quatre coins à sélectionner sur l’original pour redresser la zone. |
| Canny et morphologie | Deux seuils Canny, dilatation et érosion. |
| Formes et couleurs | Contours annotés par forme et couleur HSV. |
| Personnes HOG | Détecteur de personnes OpenCV. |
| Sacs YOLO | Modèle de détection existant et seuil de confiance. |

Le mode **Sacs YOLO** requiert `ultralytics` et un fichier de poids issu du pipeline [trash_bags](../trash_bags/README.md). Sélectionner le fichier `.pt` avec **Charger un modèle…**.
