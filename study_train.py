"""Resumable, validation-selected training for the systematic experiment."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import csv
import gc
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from torch import nn
from torch.utils.data import DataLoader

from study_data import MANIFEST, StudyDataset, fingerprint
from study_model import StudyModel, load_study_model
from train_baseline import plot_history


ROOT = Path("runs/systematic_v1")
SOURCE_FILES = ("study_data.py", "study_model.py", "study_train.py", "preprocess_faces.py", "smile_model.py")


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def atomic_checkpoint(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def metrics(labels, logits):
    labels = labels.bool()
    predicted = logits >= 0
    tp = int((predicted & labels).sum())
    fp = int((predicted & ~labels).sum())
    fn = int((~predicted & labels).sum())
    return {
        "accuracy": float((predicted == labels).float().mean()),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
        "loss": float(nn.functional.binary_cross_entropy_with_logits(logits.float(), labels.float())),
    }


def score(result):
    return result["accuracy"], -result["loss"]


def epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    labels_all = []
    logits_all = []
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels in loader:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            for start in range(0, len(labels), 16):
                part = slice(start, start + 16)
                batch = images[part].to(device)
                target = labels[part].to(device)
                logits = model(batch)
                loss = nn.functional.binary_cross_entropy_with_logits(logits, target)
                if optimizer is not None:
                    (loss * len(target) / len(labels)).backward()
                labels_all.append(target.detach().cpu())
                logits_all.append(logits.detach().cpu())
            if optimizer is not None:
                optimizer.step()
    labels = torch.cat(labels_all)
    logits = torch.cat(logits_all)
    return metrics(labels, logits), labels, logits


def make_optimizer(model, config, finetuning):
    if finetuning:
        model.enable_finetuning()
    groups = [{"params": model.classifier.parameters(), "lr": config["head_lr"]}]
    backbone = [parameter for parameter in model.features.parameters() if parameter.requires_grad]
    if backbone:
        groups.append({"params": backbone, "lr": config["backbone_lr"]})
    return torch.optim.AdamW(groups, weight_decay=config["weight_decay"])


def capture_rng():
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(), "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
        "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
    }


def restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.array(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))


def canonical_config(config):
    config = dict(config)
    if config["aligned"]:
        config["margin"] = 0.12
    else:
        config["eye_distance"], config["eye_y"] = 0.36, 0.36
    if config["architecture"] == "scratch_cnn":
        config.update(tune="all", update_bn=False, hidden=128)
    elif config["tune"] == "head":
        config.update(backbone_lr=0.0, update_bn=False)
    return config


def trial(config, budget):
    config = {
        **canonical_config(config),
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "code_sha256": hashlib.sha256(b"".join(Path(name).read_bytes() for name in SOURCE_FILES)).hexdigest(),
        "maximum_epochs": 30, "patience": 7, "selection": "accuracy, then minimum BCE",
        "threshold": 0.5, "micro_batch_size": 16,
    }
    identifier = config["architecture"] + "_" + fingerprint(config)[:12]
    directory = ROOT / "trials" / identifier
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / "trial.lock")):
        return _trial(config, budget, directory, identifier)


def _trial(config, budget, directory, identifier):
    summary_path = directory / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        if summary["epochs_completed"] >= budget or summary["early_stopped"]:
            return summary
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(config["seed"])
    train = StudyDataset("train", config)
    if config["fraction"] < 1:
        train.screening_subset(config["fraction"])
    validation = StudyDataset("validation", config)
    training_ids = {row["image"] for row in train.rows}
    validation_ids = {row["image"] for row in validation.rows}
    if training_ids & validation_ids:
        raise ValueError("Train/validation overlap.")
    if {row["group_id"] for row in train.rows} & {row["group_id"] for row in validation.rows}:
        raise ValueError("Detected face groups overlap.")
    model = StudyModel(config, pretrained=True).to(device)
    warmup = 0 if config["architecture"] == "scratch_cnn" else 2
    optimizer = make_optimizer(model, config, warmup == 0)
    scheduler = None
    history = []
    best = None
    best_epoch = 0
    seconds = 0
    last_path = directory / "last.pt"
    if last_path.exists():
        last = torch.load(last_path, map_location="cpu", weights_only=True)
        if last["config"] != config:
            raise ValueError("Trial configuration changed during resume.")
        history = last["history"]
        model.load_state_dict(last["model_state"])
        if len(history) > warmup and warmup:
            optimizer = make_optimizer(model, config, True)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 30 - warmup)
        elif not warmup:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 30)
        optimizer.load_state_dict(last["optimizer_state"])
        if scheduler is not None:
            scheduler.load_state_dict(last["scheduler_state"])
        best, best_epoch, seconds = last["best"], last["best_epoch"], last["seconds"]
        restore_rng(last["rng"])
    elif not warmup:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 30)
    atomic_json(directory / "config.json", config)
    loaders = (
        DataLoader(train, batch_size=config["batch_size"], shuffle=True),
        DataLoader(validation, batch_size=config["batch_size"]),
    )
    early_stopped = False
    print(f"START {identifier} fraction={config['fraction']} seed={config['seed']} budget={budget} device={device}", flush=True)
    for index in range(len(history) + 1, budget + 1):
        started = time.monotonic()
        if warmup and index == warmup + 1:
            optimizer = make_optimizer(model, config, True)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 30 - warmup)
        train_metrics, _, _ = epoch(model, loaders[0], device, optimizer)
        validation_metrics, _, _ = epoch(model, loaders[1], device)
        history.append({
            "epoch": index,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"validation_{key}": value for key, value in validation_metrics.items()},
        })
        if best is None or score(validation_metrics) > score(best):
            best, best_epoch = validation_metrics, index
            atomic_checkpoint(directory / "best.pt", {
                "config": config, "model_state": model.state_dict(),
                "epoch": index, "validation": best,
            })
        if scheduler is not None:
            scheduler.step()
        seconds += time.monotonic() - started
        atomic_checkpoint(last_path, {
            "config": config, "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "history": history, "best": best, "best_epoch": best_epoch,
            "seconds": seconds, "rng": capture_rng(),
        })
        print(f"{identifier} epoch={index} accuracy={validation_metrics['accuracy']:.4f} "
              f"loss={validation_metrics['loss']:.4f} elapsed={seconds:.0f}s", flush=True)
        if index - best_epoch >= config["patience"] and index > warmup:
            early_stopped = True
            break
    restored, checkpoint = load_study_model(directory / "best.pt", device)
    verified, labels, logits = epoch(restored, loaders[1], device)
    if abs(verified["loss"] - best["loss"]) > 1e-5 or verified["accuracy"] != best["accuracy"]:
        raise ValueError("Checkpoint reload did not reproduce validation metrics.")
    np.savez_compressed(directory / "validation_predictions.npz",
                        labels=labels.numpy(), logits=logits.numpy(),
                        images=np.array([row["image"] for row in validation.rows]))
    with (directory / "history.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    summary = {
        "id": identifier, "directory": str(directory), "config": config,
        "validation": verified, "best_epoch": best_epoch,
        "epochs_completed": len(history), "early_stopped": early_stopped,
        "train_count": len(train), "validation_count": len(validation),
        "training_images_sha256": fingerprint([train.rows[index]["image"] for index in train.indices]),
        "validation_images_sha256": validation.sample_fingerprint,
        "seconds": seconds, "device": device,
        "checkpoint_sha256": hashlib.sha256((directory / "best.pt").read_bytes()).hexdigest(),
        "checkpoint_reload_verified": True,
    }
    atomic_json(summary_path, summary)
    if config["fraction"] == 1:
        plot_history(history, directory / "learning_curves.png")
    del model, restored, optimizer, scheduler, train, validation, loaders
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary
