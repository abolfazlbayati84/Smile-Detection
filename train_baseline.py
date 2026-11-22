"""Train the baseline CNN using only training and validation face crops."""

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from smile_model import SmileCNN, image_tensor, load_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class FaceDataset(Dataset):
    def __init__(self, manifest, split):
        with manifest.open(encoding="utf-8", newline="") as source:
            self.rows = [
                row for row in csv.DictReader(source)
                if row["split"] == split and row["status"] == "ok"
            ]
        if not self.rows:
            raise ValueError(f"No usable images for {split}")
        self.images = []
        self.labels = []
        self.augment = split == "train"
        for row in self.rows:
            image_path = manifest.parent / row["crop"]
            gray = cv2.imdecode(np.frombuffer(image_path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
            self.images.append(image_tensor(gray))
            label = int(row["smile"])
            if label not in (0, 1):
                raise ValueError(f"Invalid smile label: {label}")
            self.labels.append(float(label))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = self.images[index]
        if self.augment:
            if torch.rand(()) < 0.5:
                image = image.flip(-1)
            image = (image + (torch.rand(()) - 0.5) * 0.2).clamp(-1, 1)
        return image, self.labels[index]


def run_epoch(model, loader, criterion, device, optimizer=None):
    model.train(optimizer is not None)
    total_loss = 0
    correct = total = tp = fp = fn = 0
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device, dtype=torch.float32)
            logits = model(images)
            loss = criterion(logits, labels)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            predicted = logits.detach() >= 0
            positive = labels == 1
            total += labels.numel()
            total_loss += loss.item() * labels.numel()
            correct += (predicted == positive).sum().item()
            tp += (predicted & positive).sum().item()
            fp += (predicted & ~positive).sum().item()
            fn += (~predicted & positive).sum().item()
    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


def plot_history(history, destination):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = [row["epoch"] for row in history]
    for axis, metric in zip(axes, ("loss", "accuracy")):
        for split in ("train", "validation"):
            axis.plot(epochs, [row[f"{split}_{metric}"] for row in history], label=split)
        axis.set(xlabel="Epoch", ylabel=metric.capitalize())
        axis.legend()
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/preprocessed_yunet/faces.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1:
        parser.error("Epochs, patience, and batch size must be positive.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    train = FaceDataset(args.manifest, "train")
    validation = FaceDataset(args.manifest, "validation")
    training_paths = {row["image"] for row in train.rows}
    if training_paths.intersection(row["image"] for row in validation.rows):
        raise ValueError("Training and validation images overlap.")
    preprocessing = {row.get("preprocessing", "yunet_square") for row in train.rows + validation.rows}
    if len(preprocessing) != 1:
        raise ValueError("Training and validation must use the same preprocessing.")
    args.output.mkdir(parents=True, exist_ok=False)
    config = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "device": device, "torch_version": str(torch.__version__),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "train_count": len(train), "validation_count": len(validation),
        "learning_rate": 0.001, "weight_decay": 0.0001,
        "input_normalization": "grayscale / 127.5 - 1",
        "preprocessing": preprocessing.pop(),
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    loaders = (
        DataLoader(train, batch_size=args.batch_size, shuffle=True),
        DataLoader(validation, batch_size=args.batch_size),
    )
    model = SmileCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    best_loss = float("inf")
    best_epoch = 0
    history = []
    started = time.monotonic()
    print(f"Device={device}, train={len(train)}, validation={len(validation)}", flush=True)
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, loaders[0], criterion, device, optimizer)
        validation_metrics = run_epoch(model, loaders[1], criterion, device)
        history.append({
            "epoch": epoch,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"validation_{key}": value for key, value in validation_metrics.items()},
        })
        with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        print(f"Epoch {epoch}: train loss={train_metrics['loss']:.4f}, "
              f"validation loss={validation_metrics['loss']:.4f}, "
              f"accuracy={validation_metrics['accuracy']:.4f}", flush=True)
        if validation_metrics["loss"] < best_loss:
            best_loss = validation_metrics["loss"]
            best_epoch = epoch
            temporary = args.output / "best.pt.tmp"
            torch.save({
                "model_state": model.state_dict(), "epoch": epoch,
                "validation": validation_metrics, "config": config,
            }, temporary)
            temporary.replace(args.output / "best.pt")
        if epoch - best_epoch >= args.patience:
            break
    restored, checkpoint = load_model(args.output / "best.pt", device)
    reloaded_metrics = run_epoch(restored, loaders[1], criterion, device)
    if abs(reloaded_metrics["loss"] - checkpoint["validation"]["loss"]) > 1e-5:
        raise RuntimeError("Reloaded model metrics differ from the saved checkpoint.")
    summary = {
        "best_epoch": best_epoch, "epochs_completed": len(history),
        "validation": reloaded_metrics, "elapsed_seconds": time.monotonic() - started,
        "checkpoint_reload_verified": True,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_history(history, args.output / "learning_curves.png")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
