#!/usr/bin/env python3
"""Fine-tune MobileNetV3-Small on a subset of PlantVillage.

The backbone starts from ImageNet weights, so a few epochs on ~900 images are
enough to get a usable classifier. Everything is measured on the dataset's own
held-out test split, and the numbers written to reports/metrics.json come from
that run - nothing in this repo quotes an accuracy that was not measured here.

    python train.py --epochs 4
    python train.py --epochs 4 --resume      # continue an interrupted run
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

DATA = "data"
MODEL_DIR = "models"
REPORT_DIR = "reports"
CHECKPOINT = os.path.join(MODEL_DIR, "checkpoint.pt")


class LeafDataset(Dataset):
    def __init__(self, root: str, classes: List[str], transform):
        self.samples = []
        self.classes = classes
        self.transform = transform
        for index, name in enumerate(classes):
            folder = os.path.join(root, name)
            if not os.path.isdir(folder):
                continue
            for filename in sorted(os.listdir(folder)):
                if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append((os.path.join(folder, filename), index))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        return self.transform(image), label


def build_transforms(image_size: int):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(image_size * 1.1)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf


def build_model(num_classes: int) -> nn.Module:
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    for parameter in model.features.parameters():
        parameter.requires_grad = False          # train the head first
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


def unfreeze_last_block(model: nn.Module) -> None:
    for parameter in model.features[-1].parameters():
        parameter.requires_grad = True


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion, device) -> Dict:
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    confusion = np.zeros((len(loader.dataset.classes), len(loader.dataset.classes)), dtype=int)
    predictions = []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        loss_sum += float(loss) * labels.size(0)
        probs = torch.softmax(logits, dim=1)
        confidence, predicted = probs.max(dim=1)
        correct += int((predicted == labels).sum())
        total += labels.size(0)
        for truth, guess in zip(labels.cpu().tolist(), predicted.cpu().tolist()):
            confusion[truth, guess] += 1
        for path_index in range(labels.size(0)):
            predictions.append({
                "true": int(labels[path_index]),
                "pred": int(predicted[path_index]),
                "confidence": round(float(confidence[path_index]), 4),
            })
    accuracy = correct / max(1, total)
    per_class = []
    for i, name in enumerate(loader.dataset.classes):
        tp = int(confusion[i, i])
        support = int(confusion[i].sum())
        predicted_total = int(confusion[:, i].sum())
        precision = tp / predicted_total if predicted_total else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class.append({
            "class": name,
            "support": support,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        })
    return {
        "accuracy": round(accuracy, 4),
        "loss": round(loss_sum / max(1, total), 4),
        "per_class": per_class,
        "confusion": confusion.tolist(),
        "predictions": predictions,
    }


def pretty(name: str) -> str:
    return name.replace("___", " - ").replace("__", " - ").replace("_", " ").strip()


def plot_confusion(confusion: np.ndarray, classes: List[str], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    size = max(6, len(classes) * 0.5)
    figure, axis = plt.subplots(figsize=(size + 2, size))
    image = axis.imshow(confusion, cmap="Blues")
    axis.set_xticks(range(len(classes)))
    axis.set_yticks(range(len(classes)))
    short = [pretty(c)[:26] for c in classes]
    axis.set_xticklabels(short, rotation=90, fontsize=7)
    axis.set_yticklabels(short, fontsize=7)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title("Plant disease classifier - held-out test split")
    for i in range(len(classes)):
        for j in range(len(classes)):
            value = confusion[i, j]
            if value:
                axis.text(j, i, str(value), ha="center", va="center", fontsize=6,
                          color="white" if value > confusion.max() / 2 else "black")
    figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_curve(history: List[dict], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(epochs, [row["train_loss"] for row in history], marker="o", label="train loss")
    axis.plot(epochs, [row["test_accuracy"] for row in history], marker="s", label="test accuracy")
    axis.set_xlabel("epoch")
    axis.set_ylabel("loss / accuracy")
    axis.set_title("Fine-tuning MobileNetV3-Small on PlantVillage")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_predictions(rows: List[dict], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = min(4, len(rows))
    rows_count = (len(rows) + columns - 1) // columns
    figure, axes = plt.subplots(rows_count, columns, figsize=(3.4 * columns, 3.9 * rows_count))
    axes = np.atleast_1d(axes).ravel()
    for axis, row in zip(axes, rows):
        image = Image.open(row["path"]).convert("RGB")
        axis.imshow(image)
        color = "green" if row["true"] == row["pred"] else "red"
        axis.set_title(f"true: {pretty(row['true'])[:24]}\npred: {pretty(row['pred'])[:24]} ({row['confidence']:.0%})",
                       fontsize=8, color=color, pad=6)
        axis.axis("off")
    for axis in axes[len(rows):]:
        axis.axis("off")
    figure.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--image-size", type=int, default=160)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--unfreeze-epoch", type=int, default=2, help="epoch after which the last block is unfrozen")
    ap.add_argument("--max-seconds", type=float, default=0, help="stop after this long and save a checkpoint")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--data", default=DATA)
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    with open(os.path.join(args.data, "classes.json")) as fh:
        classes = json.load(fh)["classes"]

    train_tf, eval_tf = build_transforms(args.image_size)
    train_set = LeafDataset(os.path.join(args.data, "train"), classes, train_tf)
    test_set = LeafDataset(os.path.join(args.data, "test"), classes, eval_tf)
    print(f"train images: {len(train_set)}  test images: {len(test_set)}  classes: {len(classes)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model(len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    start_epoch = 0
    history: List[dict] = []
    if args.resume and os.path.exists(CHECKPOINT):
        state = torch.load(CHECKPOINT, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = state["epoch"]
        history = state["history"]
        print(f"resuming from epoch {start_epoch}")

    started = time.time()
    for epoch in range(start_epoch, args.epochs):
        if epoch == args.unfreeze_epoch:
            unfreeze_last_block(model)
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr / 3)
            print("unfroze the last backbone block")

        model.train()
        running, seen = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running += float(loss) * labels.size(0)
            seen += labels.size(0)
        train_loss = running / max(1, seen)
        metrics = evaluate(model, test_loader, criterion, device)
        history.append({"epoch": epoch + 1, "train_loss": round(train_loss, 4), "test_accuracy": metrics["accuracy"]})
        print(f"epoch {epoch + 1}/{args.epochs}  train_loss {train_loss:.4f}  test_accuracy {metrics['accuracy']:.4f}")

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch + 1, "history": history}, CHECKPOINT)

        if args.max_seconds and time.time() - started > args.max_seconds and epoch + 1 < args.epochs:
            print("time budget reached, checkpoint saved - rerun with --resume")
            return 2

    metrics = evaluate(model, test_loader, criterion, device)
    model_path = os.path.join(MODEL_DIR, "plant_disease.pt")
    torch.save({"state_dict": model.state_dict(), "classes": classes, "image_size": args.image_size}, model_path)

    confusion = np.array(metrics["confusion"])
    plot_confusion(confusion, classes, os.path.join(REPORT_DIR, "confusion_matrix.png"))
    plot_curve(history, os.path.join(REPORT_DIR, "training_curve.png"))

    # Test sample paths in loader order, so the grid shows the real files.
    ordered_paths = [path for path, _ in test_set.samples]
    paired = [{"path": path, "true": classes[p["true"]], "pred": classes[p["pred"]],
               "confidence": p["confidence"]} for p, path in zip(metrics["predictions"], ordered_paths)]
    # Spread the grid across classes and make sure at least one mistake shows.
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

    summary = {
        "dataset": "GVJahnavi/Plant_village_subset (PlantVillage, 15 classes)",
        "train_images": len(train_set),
        "test_images": len(test_set),
        "classes": classes,
        "image_size": args.image_size,
        "model": "mobilenet_v3_small (ImageNet weights, last block + head fine-tuned)",
        "epochs": args.epochs,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "test_accuracy": metrics["accuracy"],
        "test_loss": metrics["loss"],
        "macro_f1": round(float(np.mean([row["f1"] for row in metrics["per_class"]])), 4),
        "history": history,
        "per_class": metrics["per_class"],
        "confusion": metrics["confusion"],
        "train_seconds": round(time.time() - started, 1),
        "device": str(device),
    }
    with open(os.path.join(REPORT_DIR, "metrics.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    print(json.dumps({k: summary[k] for k in ("test_accuracy", "macro_f1", "train_seconds", "parameters")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
