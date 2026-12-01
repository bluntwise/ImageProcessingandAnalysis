#!/usr/bin/env bash
# Pipeline complet sur une machine à GPU NVIDIA : données -> annotations -> entraînement.
# Usage : bash run_all.sh            (NUM_IMAGES=10000 MODEL=yolo26s.pt par défaut)
#         NUM_IMAGES=20000 MODEL=yolo26m.pt bash run_all.sh
# Chaque étape reprend là où elle s'était arrêtée : on peut relancer après une coupure.
set -euo pipefail
cd "$(dirname "$0")"

export PYTHONUNBUFFERED=1  # messages Python affichés tout de suite, même à travers tee

NUM_IMAGES=${NUM_IMAGES:-10000}
MODEL=${MODEL:-yolo26s.pt}
EPOCHS=${EPOCHS:-150}
NGPU=$(nvidia-smi -L | wc -l)
DEVICES=$(seq -s, 0 $((NGPU - 1)))
echo "== $NGPU GPU ($DEVICES), $NUM_IMAGES images générées, modèle $MODEL"

# Lance une commande par GPU, chacune sur sa part des données, et attend la fin de toutes.
on_each_gpu() {
    local pids=()
    for ((g = 0; g < NGPU; g++)); do
        CUDA_VISIBLE_DEVICES=$g python "$@" --shard "$g" --num-shards "$NGPU" &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid"; done  # échoue si une des parts échoue
}

echo "== 1/5 Photos réelles (Open Images)"
python download_openimages.py

echo "== 2/5 Génération d'images (FLUX.1-schnell)"
# Téléchargement unique (~33 Go) avant de lancer un processus par GPU,
# sinon chaque GPU télécharge le même modèle en même temps, sans progression visible.
echo "   téléchargement du modèle (déjà en cache = instantané)"
python -c "from diffusers import DiffusionPipeline; DiffusionPipeline.download('black-forest-labs/FLUX.1-schnell')"
on_each_gpu generate.py --num "$NUM_IMAGES"

echo "== 3/5 Annotation automatique (Grounding DINO)"
python -c "from huggingface_hub import snapshot_download; snapshot_download('IDEA-Research/grounding-dino-base')"
on_each_gpu autolabel.py

echo "== 4/5 Dataset YOLO"
python build_dataset.py

echo "== 5/5 Entraînement"
python train.py --model "$MODEL" --epochs "$EPOCHS" --device "$DEVICES"
