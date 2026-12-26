#!/usr/bin/env python3
"""Download a balanced subset of the PlantVillage leaf dataset.

Source: the Hugging Face dataset `GVJahnavi/Plant_village_subset` - a
PlantVillage subset with 15 classes and its own train/test split. The whole
split is one parquet file, so this script downloads it once (about 175 MB into
`data/_cache/`) and then samples the same number of images per class.

No Hugging Face account or token is needed: the file is public.

    python download_data.py --per-class 60 --test-per-class 15 --size 160
"""
from __future__ import annotations

import argparse
import io
import json
import os
import urllib.request
from collections import defaultdict
from typing import Dict, List

from PIL import Image

REPO = "GVJahnavi/Plant_village_subset"
PARQUET = {
    "train": f"https://huggingface.co/api/datasets/{REPO}/parquet/default/train/0.parquet",
    "test": f"https://huggingface.co/api/datasets/{REPO}/parquet/default/test/0.parquet",
}
CACHE = os.path.join("data", "_cache")


def fetch_parquet(split: str) -> str:
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{split}.parquet")
    if os.path.exists(path) and os.path.getsize(path) > 1024:
        return path
    print(f"downloading {split} split -> {path}")
    urllib.request.urlretrieve(PARQUET[split], path)
    return path


def load_split(split: str):
    import pyarrow.parquet as pq

    table = pq.read_table(fetch_parquet(split))
    images = table.column("image").to_pylist()
    labels = table.column("label").to_pylist()
    return images, labels


def class_names() -> List[str]:
    """Read the class names from the dataset card, so no extra API call is needed."""
    cache = os.path.join(CACHE, "README.md")
    if not (os.path.exists(cache) and os.path.getsize(cache) > 100):
        os.makedirs(CACHE, exist_ok=True)
        urllib.request.urlretrieve(f"https://huggingface.co/datasets/{REPO}/raw/main/README.md", cache)
    names: Dict[int, str] = {}
    inside = False
    with open(cache, encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped == "names:":
                inside = True
                continue
            if inside:
                if not stripped.startswith("'"):
                    break
                key, value = stripped.split(":", 1)
                names[int(key.strip("' "))] = value.strip()
    if not names:
        raise SystemExit("Could not read class names from the dataset card")
    return [names[i] for i in sorted(names)]


def save_balanced(images, labels, names: List[str], out_dir: str, per_class: int, size: int) -> Dict[str, int]:
    counts: Dict[str, int] = defaultdict(int)
    saved: Dict[str, int] = defaultdict(int)
    for image, label in zip(images, labels):
        name = names[int(label)]
        if counts[name] >= per_class:
            continue
        counts[name] += 1
        raw = image["bytes"] if isinstance(image, dict) else image
        if raw is None:
            continue
        pil = Image.open(io.BytesIO(raw)).convert("RGB").resize((size, size), Image.BICUBIC)
        class_dir = os.path.join(out_dir, name)
        os.makedirs(class_dir, exist_ok=True)
        pil.save(os.path.join(class_dir, f"{saved[name]:04d}.jpg"), quality=88)
        saved[name] += 1
    return dict(saved)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=60)
    ap.add_argument("--test-per-class", type=int, default=15)
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    names = class_names()
    print(f"{len(names)} classes: {names[:4]} ...")

    summary = {}
    for split, per_class in (("train", args.per_class), ("test", args.test_per_class)):
        images, labels = load_split(split)
        saved = save_balanced(images, labels, names, os.path.join(args.out, split), per_class, args.size)
        summary[split] = {"total": sum(saved.values()), "per_class": sorted(set(saved.values()))}
        print(f"{split}: {sum(saved.values())} images, {len(saved)} classes")

    with open(os.path.join(args.out, "classes.json"), "w") as fh:
        json.dump({"classes": names, "summary": summary}, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
