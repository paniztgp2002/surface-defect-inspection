"""Train a CNN defect classifier and evaluate it once on the held-out test images.

Usage:
    python -m defect_inspection.train --model small_cnn            # from scratch, fine on a CPU
    python -m defect_inspection.train --model mobilenet_v3_small   # ImageNet-pretrained, GPU recommended
    python -m defect_inspection.train --model resnet18             # ImageNet-pretrained, GPU recommended

The epoch with the best validation macro F1 is kept; the test images are only used at the end.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from defect_inspection.data import CLASSES, DATA_DIR, load_splits
from defect_inspection.metrics import evaluate
from defect_inspection.preprocess import IMAGE_SIZE, load_image, to_array

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models"
RUN_DIR = ROOT / "reports" / "runs"

AUGMENT = transforms.Compose(
    [
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
    ]
)


class TileImages(Dataset):
    def __init__(self, frame, augment: bool):
        self.paths = [DATA_DIR / p for p in frame["path"]]
        self.labels = frame["label"].map(CLASSES.index).to_numpy()
        self.augment = augment
        self.cache = {}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        if i not in self.cache:  # images are small; decode each one only once
            self.cache[i] = load_image(self.paths[i]).resize((IMAGE_SIZE, IMAGE_SIZE))
        image = AUGMENT(self.cache[i]) if self.augment else self.cache[i]
        return torch.from_numpy(to_array(image)), int(self.labels[i])


class SmallCNN(nn.Module):
    """Four conv blocks, about 0.4M parameters. A from-scratch reference point for the pretrained models."""

    def __init__(self, n_classes: int):
        super().__init__()
        blocks, channels = [], 3
        for out in (32, 64, 128, 256):
            blocks += [nn.Conv2d(channels, out, 3, padding=1), nn.BatchNorm2d(out), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            channels = out
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(channels, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name: str, pretrained: bool) -> nn.Module:
    n = len(CLASSES)
    if name == "small_cnn":
        return SmallCNN(n)
    if name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, n)
        return model
    if name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, n)
        return model
    raise ValueError(f"unknown model {name}")


def class_weights(labels: np.ndarray) -> torch.Tensor:
    """Square-root inverse frequency: rare defects count more, without overwhelming the common class."""
    counts = np.bincount(labels, minlength=len(CLASSES)).astype(np.float32)
    weights = 1.0 / np.sqrt(counts)
    return torch.tensor(weights / weights.mean())


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, labels = [], []
    for images, y in loader:
        probs.append(torch.softmax(model(images.to(device)), dim=1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


@torch.no_grad()
def cpu_latency_ms(model, n: int = 50) -> float:
    model = model.to("cpu").eval()
    x = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    model(x)  # warm-up
    start = time.perf_counter()
    for _ in range(n):
        model(x)
    return (time.perf_counter() - start) / n * 1000


def run(args) -> dict:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = load_splits()
    parts = {name: part for name, part in splits.groupby("split")}
    if args.limit:  # quick smoke tests only
        parts = {k: v.groupby("label").head(args.limit) for k, v in parts.items()}
    train_set = TileImages(parts["train"], augment=True)
    loaders = {
        "train": DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers),
        "validation": DataLoader(TileImages(parts["validation"], augment=False), batch_size=64, num_workers=args.workers),
        "test": DataLoader(TileImages(parts["test"], augment=False), batch_size=64, num_workers=args.workers),
    }

    model = build_model(args.model, pretrained=args.pretrained).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train_set.labels).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1, best_state, history = -1.0, None, []
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for images, y in loaders["train"]:
            images, y = images.to(device), y.to(device)
            loss = loss_fn(model(images), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        scheduler.step()
        val = evaluate(*predict(model, loaders["validation"], device))
        history.append({"epoch": epoch, "train_loss": round(total / len(train_set), 4), "val_macro_f1": val["macro_f1"], "val_defect_recall": val["defect_recall"]})
        print(json.dumps(history[-1]), flush=True)
        if val["macro_f1"] > best_f1:
            best_f1, best_state = val["macro_f1"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_seconds = time.perf_counter() - start

    model.load_state_dict(best_state)
    result = evaluate(*predict(model, loaders["test"], device))

    MODEL_DIR.mkdir(exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = MODEL_DIR / f"{args.model}.pt"
    torch.save(best_state, weights_path)
    run_info = {
        "model": args.model,
        "pretrained": bool(args.pretrained and args.model != "small_cnn"),
        "parameters_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "train_device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "train_seconds": round(train_seconds, 1),
        "best_validation_macro_f1": best_f1,
        "settings": {k: v for k, v in vars(args).items() if k not in ("workers", "limit")},
        "cpu_latency_ms": round(cpu_latency_ms(model), 2),
        "size_mb": round(weights_path.stat().st_size / 1e6, 1),
        "history": history,
        "test": result,
    }
    if not args.limit:
        (RUN_DIR / f"{args.model}.json").write_text(json.dumps(run_info, indent=2))
    print(json.dumps({k: result[k] for k in ("accuracy", "macro_f1", "defect_recall", "false_alarm_rate")} | {"cpu_latency_ms": run_info["cpu_latency_ms"]}))
    return run_info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="small_cnn", choices=["small_cnn", "mobilenet_v3_small", "resnet18"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="images per class per split, for smoke tests")
    args = parser.parse_args()
    # From-scratch training needs more epochs and a higher learning rate than fine-tuning.
    if args.epochs is None:
        args.epochs = 40 if args.model == "small_cnn" else 15
    if args.lr is None:
        args.lr = 2e-3 if args.model == "small_cnn" else 5e-4
    run(args)


if __name__ == "__main__":
    main()
