# Détecteur de sacs poubelles

Contrairement aux humains, aucun modèle de sacs poubelles n'existe tout fait, et aucun dataset public ne les annote. Ce dossier fabrique donc ses propres données, sans annotation à la main, puis entraîne un détecteur YOLO temps réel.

| Étape | Script | Ce qu'elle fait |
|---|---|---|
| 1 | `download_openimages.py` | ~1 200 vraies photos de poubelles (Open Images, classe « Waste container ») |
| 2 | `generate.py` | génère des photos de sacs poubelles avec FLUX.1-schnell, dans des lieux, éclairages et cadrages variés, plus 15 % d'images sans sac |
| 3 | `autolabel.py` | Grounding DINO (détecteur « zero-shot ») encadre les sacs sur toutes les images |
| 4 | `build_dataset.py` | trie les boîtes, construit le dataset YOLO et des aperçus dans `data/preview/` |
| 5 | `train.py` | affine YOLO26 (pré-entraîné sur COCO) sur la classe `trash_bag` |
| — | `detect.py` | détection sur une image, une vidéo ou la webcam, comme `detector/human_detector.py` |

**Pourquoi Grounding DINO avec des poubelles dans la requête ?** Avec « garbage bag » ou « trash bag », Grounding DINO encadre aussi les poubelles. On lui demande donc `plastic bag. trash can. wheelie bin. dumpster.` : chaque poubelle reçoit sa propre étiquette, et seules les boîtes « plastic bag » sont gardées.

## Sur la machine GPU

Tout se fait en SSH, sans interface graphique. Une fois pour toutes, depuis n'importe quel navigateur (Mac, téléphone) : accepter les conditions de FLUX.1-schnell sur https://huggingface.co/black-forest-labs/FLUX.1-schnell et créer un token de lecture sur https://huggingface.co/settings/tokens (compte Hugging Face gratuit). `start.sh` demandera de coller ce token. Ensuite, sur la machine :

```bash
git clone -b trash-bags https://github.com/bluntwise/ImageProcessingandAnalysis.git
cd ImageProcessingandAnalysis
tmux new -s bags                 # pour que ça continue si la connexion SSH coupe (sans tmux : screen -S bags)
bash trash_bags/start.sh
```

`start.sh` crée l'environnement Python, installe torch (CUDA 12.8 ; autre version : `TORCH_INDEX=https://download.pytorch.org/whl/cu126`) et les dépendances, demande la connexion Hugging Face si besoin (`hf auth login`, ou exporter `HF_TOKEN`), puis lance `run_all.sh`. Journal complet dans `trash_bags/data/run.log`. Variables : `NUM_IMAGES=20000 MODEL=yolo26m.pt EPOCHS=200 bash trash_bags/start.sh`.

`run_all.sh` lance la génération et l'annotation sur chaque GPU en parallèle, puis l'entraînement en distribué (DDP) sur tous les GPU. Chaque étape reprend où elle s'était arrêtée. Avec 2 H200 et 10 000 images, comptez de l'ordre de 2 h au total (estimation : non mesurée).

**Avant de faire confiance au modèle, regarder `data/preview/`** : ce sont des images prises au hasard, avec les boîtes qui serviront à l'entraînement. Si elles sont mauvaises, régler le tri sans tout relancer :

```bash
python build_dataset.py --min-score 0.45     # plus strict
python train.py --device 0,1
```

Résultats : courbes et métriques dans `data/runs/trash_bags/`, meilleur modèle copié dans `weights/trash_bags.pt`. Ce fichier (~20 Mo) peut être commité, ou récupéré avec `scp`.

## Sur le Mac (détection)

Pas besoin de GPU NVIDIA pour détecter :

```bash
pip install ultralytics
python trash_bags/detect.py photo.jpg          # -> photo_bags.jpg
python trash_bags/detect.py 0                   # webcam, Échap pour quitter
python trash_bags/detect.py video.mp4 --conf 0.5
```

## Limites

- Les sacs « positifs » de l'entraînement sont surtout des images générées. La validation sur photos réelles (Open Images) mesure surtout les fausses détections sur des poubelles. Pour savoir si le modèle marche vraiment, testez-le sur vos propres photos de rue.
- Les annotations sont automatiques, donc imparfaites : des sacs ratés, des boîtes approximatives. YOLO tolère un peu de bruit, mais c'est la principale limite de la précision.
- Licences : photos Open Images en CC BY 2.0, FLUX.1-schnell en Apache 2.0, Grounding DINO en Apache 2.0, Ultralytics YOLO en AGPL-3.0.
