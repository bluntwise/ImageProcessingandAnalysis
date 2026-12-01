"""Étape 3 : annote automatiquement toutes les images avec Grounding DINO.

Grounding DINO est un détecteur « zero-shot » : il trouve un objet décrit par du texte
(ici « garbage bag ») sans avoir été entraîné dessus. Il est trop lent pour du temps réel,
mais assez bon pour fabriquer les annotations qui serviront à entraîner YOLO, rapide.

Requête : « plastic bag » + des classes concurrentes (poubelles, conteneurs). Sans elles,
Grounding DINO encadre les poubelles en croyant voir des sacs (« garbage bag » ou
« trash bag » l'attirent vers les conteneurs). Avec elles, chaque poubelle reçoit
l'étiquette « trash can » et build_dataset.py ne garde que les boîtes « plastic bag ».

Les boîtes sont enregistrées brutes (seuil bas, avec leur étiquette) dans
data/autolabels/<image>.json ; build_dataset.py applique ensuite le vrai seuil, ce qui
permet de le régler sans relancer.

    CUDA_VISIBLE_DEVICES=0 python autolabel.py --shard 0 --num-shards 2 &
    CUDA_VISIBLE_DEVICES=1 python autolabel.py --shard 1 --num-shards 2 &
"""

import argparse
import json

import torch
from PIL import Image
from tqdm import tqdm

from common import AUTO_DIR, GEN_DIR, OI_DIR, list_images, shard

PROMPT = "plastic bag. trash can. wheelie bin. dumpster."


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="IDEA-Research/grounding-dino-base")
    parser.add_argument("--prompt", default=PROMPT, help="classes en minuscules, chacune terminée par un point")
    parser.add_argument("--threshold", type=float, default=0.2, help="seuil bas : le tri se fait plus tard")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="n'annoter que N images (test)")
    args = parser.parse_args()

    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    images = list_images(OI_DIR / "images") + list_images(GEN_DIR / "images")
    images = shard(images, args.shard, args.num_shards)
    AUTO_DIR.mkdir(parents=True, exist_ok=True)
    todo = [p for p in images if not (AUTO_DIR / f"{p.stem}.json").exists()]
    if args.limit:
        todo = todo[:args.limit]
    print(f"shard {args.shard}/{args.num_shards} : {len(images)} images, {len(todo)} à annoter")
    if not todo:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.model).to(device).eval()

    for i in tqdm(range(0, len(todo), args.batch), desc=f"Grounding DINO shard {args.shard}"):
        paths = todo[i:i + args.batch]
        pil = [Image.open(p).convert("RGB") for p in paths]
        inputs = processor(images=pil, text=[args.prompt] * len(pil), return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = model(**inputs)
        results = processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=args.threshold, text_threshold=args.threshold,
            target_sizes=[img.size[::-1] for img in pil])

        for path, img, res in zip(paths, pil, results):
            boxes = [[round(float(v), 1) for v in box] + [round(float(s), 4), label]
                     for box, s, label in zip(res["boxes"], res["scores"], res["text_labels"])]
            (AUTO_DIR / f"{path.stem}.json").write_text(json.dumps(
                {"file": path.name, "width": img.width, "height": img.height, "boxes": boxes}))


if __name__ == "__main__":
    main()
