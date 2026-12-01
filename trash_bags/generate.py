"""Étape 2 : génère des photos de sacs poubelles avec un modèle texte -> image (FLUX.1-schnell).

Les prompts combinent au hasard couleur du sac, quantité, état, lieu, météo et cadrage,
pour couvrir les situations réelles. Une partie des images (--negative-ratio) montre les
mêmes lieux SANS sac, ou des objets qui y ressemblent (sac à dos, pneus, rochers...) :
ce sont les exemples négatifs.

Un processus par GPU, chacun prend une part des images (--shard i --num-shards N).
Relancer la commande reprend là où elle s'était arrêtée.

    CUDA_VISIBLE_DEVICES=0 python generate.py --num 8000 --shard 0 --num-shards 2 &
    CUDA_VISIBLE_DEVICES=1 python generate.py --num 8000 --shard 1 --num-shards 2 &

FLUX.1-schnell est sous licence Apache 2.0 mais il faut accepter ses conditions sur
https://huggingface.co/black-forest-labs/FLUX.1-schnell puis se connecter : `hf auth login`.
"""

import argparse
import json
import random

import torch
from tqdm import tqdm

from common import GEN_DIR, shard

BAG_COLORS = ["black", "black", "black", "dark grey", "grey", "blue", "green", "white",
              "semi-transparent", "yellow", "orange", "red"]
BAG_COUNTS = ["a single", "two", "three", "a few", "a pile of", "a large heap of",
              "a row of", "several"]
BAG_STATES = ["tied", "tied", "bulging", "overflowing", "torn", "half-empty", "knotted",
              "wet", "crumpled", ""]
PLACES = [
    "on a city sidewalk", "next to green wheelie bins", "on the curb of a residential street",
    "in a narrow back alley", "beside a park bench", "at the edge of a parking lot",
    "in front of a shop at night", "next to a lamp post", "on a kitchen floor",
    "inside an apartment building hallway", "near a construction site fence",
    "on roadside grass", "on a beach", "in a forest clearing", "on a snowy sidewalk",
    "next to a dumpster", "on a balcony", "in a garage", "under a bridge",
    "at a rest area along a highway", "in front of a house on collection day",
    "in a rural lane", "on cobblestones in an old European town", "in a subway station",
]
LIGHTS = ["on a sunny day", "on an overcast day", "at dusk", "at night under street lights",
          "in the rain", "in early morning light", "in harsh midday sun", "in fog", ""]
CAMERAS = [
    "smartphone photo", "wide shot", "close-up photo", "photo taken from far away",
    "CCTV camera view from above", "dashcam view from a car", "photo from eye level",
    "slightly blurry handheld photo", "photo from a low angle", "street-level photo",
]
STYLE = "realistic photograph, natural colors, high detail"

# Négatifs : les mêmes lieux sans sac, ou des objets faciles à confondre avec un sac
NEG_SUBJECTS = [
    "an empty clean area", "empty wheelie bins with closed lids", "a parked black car",
    "a black backpack", "a pile of old car tires", "dark rocks", "a black dog lying down",
    "a person in a black raincoat", "sandbags", "a black suitcase", "a folded black tarp",
    "shopping bags held by a person", "a stack of cardboard boxes", "a bicycle",
    "bushes and shrubs", "a black leather sofa", "a pile of firewood", "a manhole cover",
]

SIZES = [(1024, 768), (768, 1024), (1024, 1024), (1216, 832), (832, 1216), (1344, 768)]


def make_prompt(rng, negative):
    place, light, camera = rng.choice(PLACES), rng.choice(LIGHTS), rng.choice(CAMERAS)
    if negative:
        subject = rng.choice(NEG_SUBJECTS)
        text = f"{camera} of {subject} {place} {light}, no garbage bags, no trash"
    else:
        count, color, state = rng.choice(BAG_COUNTS), rng.choice(BAG_COLORS), rng.choice(BAG_STATES)
        plural = "bag" if count == "a single" else "bags"
        text = f"{camera} of {count} {state} {color} plastic garbage {plural} {place} {light}"
    text = " ".join(f"{text}, {STYLE}".split())  # retire les doubles espaces
    return text.replace(" ,", ",")


def build_jobs(num, negative_ratio, seed):
    """Liste déterministe de tous les prompts : tous les GPU calculent la même."""
    rng = random.Random(seed)
    jobs = []
    for idx in range(num):
        negative = rng.random() < negative_ratio
        jobs.append({"idx": idx, "file": f"gen_{idx:06d}.jpg", "negative": negative,
                     "prompt": make_prompt(rng, negative), "size": rng.choice(SIZES)})
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num", type=int, default=8000, help="nombre total d'images (tous GPU confondus)")
    parser.add_argument("--negative-ratio", type=float, default=0.15)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--model", default="black-forest-labs/FLUX.1-schnell")
    parser.add_argument("--steps", type=int, default=4, help="4 suffit pour schnell")
    parser.add_argument("--guidance", type=float, default=0.0, help="0 pour schnell")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, nargs=2, metavar=("W", "H"),
                        help="taille unique au lieu des formats variés (multiples de 16)")
    parser.add_argument("--dry-run", action="store_true", help="affiche quelques prompts et s'arrête")
    args = parser.parse_args()

    jobs = shard(build_jobs(args.num, args.negative_ratio, args.seed), args.shard, args.num_shards)
    if args.size:
        for job in jobs:
            job["size"] = tuple(args.size)
    if args.dry_run:
        for job in jobs[:15]:
            print(("NEG " if job["negative"] else "POS ") + job["prompt"])
        return

    out_dir = GEN_DIR / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (out_dir / j["file"]).exists()]
    print(f"shard {args.shard}/{args.num_shards} : {len(jobs)} images, {len(todo)} restantes")

    # Le fichier de prompts est réécrit en entier : il décrit toutes les images du shard
    with open(GEN_DIR / f"prompts_{args.shard}.jsonl", "w") as f:
        for job in jobs:
            f.write(json.dumps({k: job[k] for k in ("file", "negative", "prompt")}) + "\n")
    if not todo:
        return

    from diffusers import DiffusionPipeline  # import tardif : --dry-run marche sans GPU

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    pipe = DiffusionPipeline.from_pretrained(args.model, torch_dtype=dtype).to(device)
    pipe.set_progress_bar_config(disable=True)

    # Une même passe exige une même taille d'image : on regroupe les prompts par taille
    by_size = {}
    for job in todo:
        by_size.setdefault(tuple(job["size"]), []).append(job)
    batches = [group[i:i + args.batch] for group in by_size.values()
               for i in range(0, len(group), args.batch)]

    for batch in tqdm(batches, desc=f"GPU shard {args.shard}"):
        w, h = batch[0]["size"]
        generators = [torch.Generator(device).manual_seed(args.seed * 1_000_003 + j["idx"]) for j in batch]
        images = pipe(prompt=[j["prompt"] for j in batch], width=w, height=h,
                      num_inference_steps=args.steps, guidance_scale=args.guidance,
                      generator=generators).images
        for job, img in zip(batch, images):
            tmp = out_dir / (job["file"] + ".tmp")
            img.save(tmp, "JPEG", quality=92)
            tmp.rename(out_dir / job["file"])


if __name__ == "__main__":
    main()
