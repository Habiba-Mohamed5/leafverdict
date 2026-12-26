#!/usr/bin/env python3
"""Classify a leaf photo with the trained model.

    python predict.py --image my_leaf.jpg
    python predict.py --image leaf1.jpg leaf2.jpg --top-k 3 --save out.png
"""
from __future__ import annotations

import argparse
import json
from typing import List

import torch
import torch.nn as nn
from PIL import Image, ImageDraw

from evaluate import load_model
from train import build_transforms, pretty


def predict(paths: List[str], top_k: int = 3, save: str = "") -> List[dict]:
    model, classes, image_size = load_model()
    _, eval_tf = build_transforms(image_size)
    results = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        tensor = eval_tf(image).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0]
        values, indices = probs.topk(min(top_k, len(classes)))
        results.append({
            "image": path,
            "top": [{"class": classes[int(i)], "label": pretty(classes[int(i)]),
                     "probability": round(float(v), 4)} for v, i in zip(values, indices)],
        })

    if save and results:
        image = Image.open(results[0]["image"]).convert("RGB").resize((420, 420))
        draw = ImageDraw.Draw(image)
        for row, item in enumerate(results[0]["top"]):
            text = f"{item['label'][:34]}  {item['probability']:.0%}"
            draw.rectangle([0, 8 + row * 20, 420, 26 + row * 20], fill=(0, 0, 0))
            draw.text((6, 10 + row * 20), text, fill=(255, 255, 255))
        image.save(save)
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", nargs="+", required=True)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--save", default="")
    args = ap.parse_args()
    results = predict(args.image, args.top_k, args.save)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
