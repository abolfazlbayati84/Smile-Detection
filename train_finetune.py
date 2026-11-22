"""Compare fine-tuned ImageNet CNNs on the existing aligned GENKI-4K split."""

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
from torch.utils.data import DataLoader

from finetune_model import FineTuneSmileCNN, load_finetuned_model
from train_baseline import FaceDataset, plot_history, run_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("efficientnet_b0", "resnet18"), required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/preprocessed_aligned/faces.csv"))
    parser.add_argument("--reference", type=Path, default=Path("runs/baseline_aligned"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if min(args.epochs, args.warmup_epochs, args.patience, args.batch_size, args.image_size) < 1:
        parser.error("Training sizes and durations must be positive.")
    if args.warmup_epochs >= args.epochs:
        parser.error("Fine-tuning requires epochs after warmup.")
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
    reference_config = json.loads((args.reference / "config.json").read_text())
    if reference_config["manifest_sha256"] != manifest_hash:
        parser.error("Model comparison requires the same manifest as the reference.")
    train = FaceDataset(args.manifest, "train")
    validation = FaceDataset(args.manifest, "validation")
    if {row["image"] for row in train.rows}.intersection(row["image"] for row in validation.rows):
        parser.error("Training and validation images overlap.")
    preprocessing = {row.get("preprocessing", "yunet_square") for row in train.rows + validation.rows}
    if len(preprocessing) != 1:
        parser.error("Mixed preprocessing in the selected dataset.")
    args.output.mkdir(parents=True, exist_ok=False)
    config = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "device": device, "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "manifest_sha256": manifest_hash, "weights": "IMAGENET1K_V1",
        "train_count": len(train), "validation_count": len(validation),
        "preprocessing": preprocessing.pop(),
        "backbone_learning_rate": 0.0001, "head_learning_rate": 0.001,
        "weight_decay": 0.0001, "batch_norm_running_statistics": "frozen",
        "input_normalization": "baseline grayscale to replicated RGB, resize, ImageNet normalization",
        "augmentation": "baseline horizontal flip and small brightness changes",
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    started = time.monotonic()
    model = FineTuneSmileCNN(args.architecture, args.image_size, pretrained=True).to(device)
    loaders = (
        DataLoader(train, batch_size=args.batch_size, shuffle=True),
        DataLoader(validation, batch_size=args.batch_size),
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=0.001, weight_decay=0.0001)
    best_loss = float("inf")
    best_epoch = 0
    best_finetune_epoch = args.warmup_epochs
    best_finetune_loss = float("inf")
    history = []
    scheduler = None
    print(f"{args.architecture}, device={device}, train={len(train)}, validation={len(validation)}", flush=True)
    for epoch in range(1, args.epochs + 1):
        if epoch == args.warmup_epochs + 1:
            model.enable_finetuning()
            optimizer = torch.optim.AdamW([
                {"params": [parameter for parameter in model.features.parameters() if parameter.requires_grad],
                 "lr": 0.0001},
                {"params": model.classifier.parameters(), "lr": 0.001},
            ], weight_decay=0.0001)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs - args.warmup_epochs
            )
            print("Enabled final feature blocks for fine-tuning.", flush=True)
        epoch_started = time.monotonic()
        train_metrics = run_epoch(model, loaders[0], criterion, device, optimizer)
        validation_metrics = run_epoch(model, loaders[1], criterion, device)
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
              f"accuracy={validation_metrics['accuracy']:.4f}, "
              f"seconds={time.monotonic() - epoch_started:.1f}", flush=True)
        if validation_metrics["loss"] < best_loss:
            best_loss = validation_metrics["loss"]
            best_epoch = epoch
            temporary = args.output / "best.pt.tmp"
            torch.save({
                "model_state": model.state_dict(), "epoch": epoch,
                "validation": validation_metrics, "config": config,
            }, temporary)
            temporary.replace(args.output / "best.pt")
        if scheduler is not None:
            scheduler.step()
            if validation_metrics["loss"] < best_finetune_loss:
                best_finetune_loss = validation_metrics["loss"]
                best_finetune_epoch = epoch
            if epoch - best_finetune_epoch >= args.patience:
                break
    restored, checkpoint = load_finetuned_model(args.output / "best.pt", device)
    reloaded_metrics = run_epoch(restored, loaders[1], criterion, device)
    if abs(reloaded_metrics["loss"] - checkpoint["validation"]["loss"]) > 1e-5:
        raise RuntimeError("Reloaded checkpoint metrics differ from training.")
    summary = {
        "best_epoch": best_epoch, "epochs_completed": len(history),
        "validation": reloaded_metrics,
        "elapsed_seconds": time.monotonic() - started,
        "checkpoint_reload_verified": True,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_history(history, args.output / "learning_curves.png")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
