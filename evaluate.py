#!/usr/bin/env python3
"""Re-score the saved model on the held-out test split and redraw the reports.

    python evaluate.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v3_small

from train import (REPORT_DIR, LeafDataset, build_transforms, evaluate, plot_confusion,
                   plot_curve, plot_predictions)


def load_model(path: str = os.path.join("models", "plant_disease.pt")):
    checkpoint = torch.load(path, map_location="cpu")
    model = mobilenet_v3_small(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["classes"], checkpoint["image_size"]


def main() -> int:
    model, classes, image_size = load_model()
    _, eval_tf = build_transforms(image_size)
    test_set = LeafDataset(os.path.join("data", "test"), classes, eval_tf)
    loader = DataLoader(test_set, batch_size=32, shuffle=False, num_workers=0)
    loader.dataset.classes = classes
    metrics = evaluate(model, loader, nn.CrossEntropyLoss(), torch.device("cpu"))

    confusion = np.array(metrics["confusion"])
    plot_confusion(confusion, classes, os.path.join(REPORT_DIR, "confusion_matrix.png"))

    paths = [path for path, _ in test_set.samples]
    paired = [{"path": path, "true": classes[p["true"]], "pred": classes[p["pred"]], "confidence": p["confidence"]}
              for p, path in zip(metrics["predictions"], paths)]
    grid, seen = [], set()
    for row in paired:
        if row["true"] not in seen:
            seen.add(row["true"])
            grid.append(row)
        if len(grid) >= 8:
            break
    mistake = next((row for row in paired if row["true"] != row["pred"]), None)
    if mistake is not None and mistake not in grid:
        grid[-1] = mistake
    plot_predictions(grid, os.path.join(REPORT_DIR, "sample_predictions.png"))

    metrics_path = os.path.join(REPORT_DIR, "metrics.json")
    summary = json.load(open(metrics_path)) if os.path.exists(metrics_path) else {}
    summary.update({
        "test_images": len(test_set),
        "test_accuracy": metrics["accuracy"],
        "test_loss": metrics["loss"],
        "macro_f1": round(float(np.mean([row["f1"] for row in metrics["per_class"]])), 4),
        "per_class": metrics["per_class"],
        "confusion": metrics["confusion"],
    })
    if summary.get("history"):
        plot_curve(summary["history"], os.path.join(REPORT_DIR, "training_curve.png"))
    with open(metrics_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps({"accuracy": metrics["accuracy"], "macro_f1": summary["macro_f1"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
