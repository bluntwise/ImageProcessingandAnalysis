#!/usr/bin/env bash
# Une seule commande sur la machine GPU : installation + pipeline complet.
#   bash trash_bags/start.sh
#   NUM_IMAGES=20000 MODEL=yolo26m.pt bash trash_bags/start.sh
#   GPUS=1 CACHE=disk bash trash_bags/start.sh     # machine partagée : un GPU, peu de RAM
# Le journal complet est écrit dans trash_bags/data/run.log. Relancer reprend où ça s'était arrêté.
set -euo pipefail
cd "$(dirname "$0")"

command -v nvidia-smi >/dev/null || { echo "Aucun GPU NVIDIA détecté (nvidia-smi introuvable)"; exit 1; }

# 1. Environnement Python (une seule fois)
if [ ! -f .venv/.installed ]; then
    echo "== Création de l'environnement Python"
    rm -rf .venv  # reste éventuel d'une installation interrompue
    if ! python3 -m venv .venv >/dev/null 2>&1; then
        # Debian/Ubuntu sans le paquet python3-venv (et sans sudo pour l'installer) :
        # environnement sans pip, puis pip installé par son script officiel.
        echo "   python3-venv absent : installation de pip via get-pip.py"
        rm -rf .venv
        python3 -m venv --without-pip .venv
        curl -sSfL https://bootstrap.pypa.io/get-pip.py -o .venv/get-pip.py
        .venv/bin/python .venv/get-pip.py -q
    fi
    .venv/bin/python -m pip install -q --upgrade pip
    echo "== Installation de torch (CUDA, ~3-4 Go : quelques minutes)"
    .venv/bin/pip install --progress-bar on torch torchvision --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
    echo "== Installation des autres dépendances"
    .venv/bin/pip install --progress-bar on -r requirements.txt
    # Serveur sans écran : opencv-python (tiré par ultralytics) exige libGL, souvent absente.
    # La version headless fournit le même module cv2, sans interface graphique.
    .venv/bin/pip uninstall -q -y opencv-python
    .venv/bin/pip install -q opencv-python-headless
    touch .venv/.installed  # marqueur : l'installation est allée au bout
fi
.venv/bin/python -c "import cv2, ultralytics" || { echo "Import d'OpenCV/Ultralytics impossible, voir l'erreur ci-dessus"; exit 1; }
source .venv/bin/activate
python -c "import torch; assert torch.cuda.is_available(), 'torch ne voit pas le GPU'; print('==', torch.cuda.device_count(), 'GPU :', torch.cuda.get_device_name(0))"

# 2. Hugging Face : FLUX.1-schnell demande d'être connecté et d'avoir accepté ses conditions
if [ -z "${HF_TOKEN:-}" ] && ! hf auth whoami >/dev/null 2>&1; then
    echo "== Connexion Hugging Face requise."
    echo "   Accepter d'abord les conditions sur https://huggingface.co/black-forest-labs/FLUX.1-schnell"
    hf auth login
fi
python - <<'EOF'
from huggingface_hub import HfApi
from huggingface_hub.errors import GatedRepoError
try:
    HfApi().auth_check("black-forest-labs/FLUX.1-schnell")
except GatedRepoError:
    raise SystemExit("Accès refusé à FLUX.1-schnell : accepter les conditions sur "
                     "https://huggingface.co/black-forest-labs/FLUX.1-schnell puis relancer")
EOF

# 3. Pipeline complet, journalisé
mkdir -p data
# nice : priorité CPU basse, les autres utilisateurs de la machine passent avant
nice -n 10 bash run_all.sh 2>&1 | tee -a data/run.log
