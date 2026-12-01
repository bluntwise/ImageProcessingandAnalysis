"""Étape 1 : télécharge des photos réelles depuis Open Images (Google, licence CC BY).

Open Images n'a pas de classe « sac poubelle ». On prend les images de la classe
« Waste container » (~1 200 photos de poubelles, parfois avec des sacs à côté) : de vraies
photos, réannotées à l'étape 3 par Grounding DINO. Celles sans sac deviennent des exemples
négatifs, pour que le modèle ne confonde pas sac et poubelle.

--plastic-bags ajoute la classe « Plastic bag » (~430 photos), mais ce sont surtout des
emballages et des sacs de courses, pas des sacs poubelles : désactivé par défaut.

    python download_openimages.py                       # train + validation + test
    python download_openimages.py --splits validation --max-per-split 50   # test rapide

Le fichier d'annotations du split train fait 2,2 Go : il est lu en flux, sans être stocké.
"""

import argparse
import csv
import io
import json
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image
from tqdm import tqdm

from common import OI_DIR

BBOX_URLS = {
    "train": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
    "validation": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
}
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"

# Identifiants des classes dans oidv7-class-descriptions-boxable.csv
WASTE_CONTAINER = {"/m/0bjyj5": "Waste container"}
PLASTIC_BAG = {"/m/05gqfk": "Plastic bag"}


def find_images(split, classes):
    """{image_id: [noms de classes]} pour les images du split qui contiennent une classe voulue."""
    found = {}
    with requests.get(BBOX_URLS[split], stream=True, timeout=60) as r:
        r.raise_for_status()
        size = int(r.headers.get("content-length", 0))
        with tqdm(total=size, unit="B", unit_scale=True, desc=f"annotations {split}") as bar:
            def lines():
                for line in r.iter_lines(chunk_size=1 << 20, decode_unicode=True):
                    bar.update(len(line) + 1)
                    yield line
            reader = csv.reader(lines())
            next(reader)  # en-tête
            for row in reader:
                if row and row[2] in classes:
                    found.setdefault(row[0], set()).add(classes[row[2]])
    return {k: sorted(v) for k, v in found.items()}


def download(split, image_id, max_side):
    out = OI_DIR / "images" / f"oi_{image_id}.jpg"
    if out.exists():
        return True
    try:
        r = requests.get(IMAGE_URL.format(split=split, image_id=image_id), timeout=30)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
    except Exception:
        return False
    img.thumbnail((max_side, max_side))  # inutile de garder des images de 4000 px
    tmp = out.with_suffix(".tmp")
    img.save(tmp, "JPEG", quality=92)
    tmp.rename(out)  # écriture atomique : une image interrompue n'est jamais à moitié écrite
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"], choices=list(BBOX_URLS))
    parser.add_argument("--max-per-split", type=int, default=0, help="0 = tout")
    parser.add_argument("--max-side", type=int, default=1280, help="taille max des images enregistrées")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--plastic-bags", action="store_true", help="ajouter la classe Plastic bag")
    args = parser.parse_args()

    (OI_DIR / "images").mkdir(parents=True, exist_ok=True)
    manifest_path = OI_DIR / "manifest.jsonl"
    manifest = {}
    if manifest_path.exists():
        for line in manifest_path.read_text().splitlines():
            entry = json.loads(line)
            manifest[entry["id"]] = entry

    for split in args.splits:
        images = find_images(split, {**WASTE_CONTAINER, **(PLASTIC_BAG if args.plastic_bags else {})})
        ids = sorted(images)
        if args.max_per_split:
            ids = ids[:args.max_per_split]
        print(f"{split} : {len(images)} images trouvées, {len(ids)} à télécharger")

        with ThreadPoolExecutor(args.workers) as pool:
            ok = list(tqdm(pool.map(lambda i: download(split, i, args.max_side), ids),
                           total=len(ids), desc=f"images {split}"))
        for image_id, success in zip(ids, ok):
            if success:
                manifest[image_id] = {"id": image_id, "file": f"oi_{image_id}.jpg",
                                      "split": split, "classes": images[image_id]}
        print(f"{split} : {sum(ok)} images téléchargées, {len(ok) - sum(ok)} échecs")

    manifest_path.write_text("".join(json.dumps(e) + "\n" for e in manifest.values()))
    print(f"{len(manifest)} images au total dans {OI_DIR}")


if __name__ == "__main__":
    main()
