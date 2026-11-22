"""Train a smile classification head on fixed ImageNet MobileNetV3 features."""

import argparse
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_baseline import FaceDataset, plot_history, run_epoch
from transfer_model import TransferSmileCNN, load_transfer_model, transfer_inputs


def extract_dataset(model, dataset, batch_size, device, include_flipped=False):
    dataset.augment = False
    feature_batches = []
    label_batches = []
    with torch.no_grad():
        for index, (images, labels) in enumerate(DataLoader(dataset, batch_size=batch_size), 1):
            variants = (images, images.flip(-1)) if include_flipped else (images,)
            for variant in variants:
                features = model.extract_features(transfer_inputs(variant).to(device))
                feature_batches.append(features.cpu())
                label_batches.append(labels.float())
            if index % 25 == 0:
                print(f"Extracted {min(index * batch_size, len(dataset))}/{len(dataset)} images", flush=True)
    return TensorDataset(torch.cat(feature_batches), torch.cat(label_batches))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/preprocessed_yunet/faces.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/transfer_mobilenet"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1:
        parser.error("Epochs, patience, and batch size must be positive.")
    os.environ.setdefault("TORCH_HOME", str(Path("data/torch").resolve()))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    baseline_config = json.loads((args.baseline / "config.json").read_text(encoding="utf-8"))
    if baseline_config["manifest_sha256"] != manifest_hash:
        parser.error("Comparison requires the same crop manifest as the baseline.")
    train = FaceDataset(args.manifest, "train")
    validation = FaceDataset(args.manifest, "validation")
    if {row["image"] for row in train.rows}.intersection(row["image"] for row in validation.rows):
        parser.error("Training and validation images overlap.")
    args.output.mkdir(parents=True, exist_ok=False)
    config = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "device": device, "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "manifest_sha256": manifest_hash,
        "train_count": len(train), "validation_count": len(validation),
        "architecture": "mobilenet_v3_small", "weights": "IMAGENET1K_V1",
        "strategy": "frozen backbone, cached features, trained binary head",
        "augmentation": "original and horizontal flip for training only",
        "learning_rate": 0.001, "weight_decay": 0.0001,
        "input_normalization": "replicated grayscale RGB, ImageNet weights transforms",
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    started = time.monotonic()
    model = TransferSmileCNN(pretrained=True).to(device).eval()
    initial_backbone = {
        key: value.detach().cpu().clone() for key, value in model.features.state_dict().items()
    }
    print(f"Device={device}, train={len(train)}, validation={len(validation)}", flush=True)
    training_features = extract_dataset(model, train, args.batch_size, device, include_flipped=True)
    validation_features = extract_dataset(model, validation, args.batch_size, device)
    loaders = (
        DataLoader(training_features, batch_size=args.batch_size, shuffle=True),
        DataLoader(validation_features, batch_size=args.batch_size),
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=0.001, weight_decay=0.0001)
    best_loss = float("inf")
    best_epoch = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model.classifier, loaders[0], criterion, device, optimizer)
        validation_metrics = run_epoch(model.classifier, loaders[1], criterion, device)
        history.append({
            "epoch": epoch,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"validation_{key}": value for key, value in validation_metrics.items()},
        })
        with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        print(f"Epoch {epoch}: validation loss={validation_metrics['loss']:.4f}, "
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
    if any(not torch.equal(value.cpu(), initial_backbone[key])
           for key, value in model.features.state_dict().items()):
        raise RuntimeError("Frozen backbone weights or batch-normalization statistics changed.")
    restored, checkpoint = load_transfer_model(args.output / "best.pt", device)
    # Verify through the complete image-to-logit model, independently of feature caching.
    validation.augment = False
    full_inputs = TensorDataset(
        transfer_inputs(torch.stack(validation.images)),
        torch.tensor(validation.labels),
    )
    reloaded_metrics = run_epoch(
        restored, DataLoader(full_inputs, batch_size=args.batch_size), criterion, device
    )
    if abs(reloaded_metrics["loss"] - checkpoint["validation"]["loss"]) > 1e-5:
        raise RuntimeError("Full-model inference disagrees with cached-feature validation.")
    summary = {
        "best_epoch": best_epoch, "epochs_completed": len(history),
        "validation": reloaded_metrics, "elapsed_seconds": time.monotonic() - started,
        "checkpoint_reload_verified": True, "frozen_backbone_verified": True,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    baseline = json.loads((args.baseline / "summary.json").read_text(encoding="utf-8"))
    comparison = {
        "manifest_sha256": manifest_hash, "subset": "validation",
        "baseline": baseline["validation"], "transfer": reloaded_metrics,
    }
    (args.output / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    plot_history(history, args.output / "learning_curves.png")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
