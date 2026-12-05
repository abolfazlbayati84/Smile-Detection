"""Preregistered multi-stage search, seed replication, and sealed test evaluation."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TORCH_HOME", str(__import__("pathlib").Path("data/torch").resolve()))

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from filelock import FileLock
from torch.utils.data import DataLoader

from study_data import MANIFEST, RAW_ROOT, StudyDataset, fingerprint
from study_model import load_study_model
from study_train import ROOT, atomic_json, epoch, metrics, score, trial


ARCHITECTURES = ("scratch_cnn", "mobilenet_v3_small", "efficientnet_b0", "resnet18")
PROTOCOL = {
    "version": 1,
    "architectures": ARCHITECTURES,
    "screening": {"fraction_of_training": 0.35, "epochs": 4, "subset_seed": 1907},
    "promotion": {"candidates_per_architecture": 3, "epochs": 12},
    "finalists": {"candidates_per_architecture": 2, "maximum_epochs": 30},
    "replication_seeds": [42, 17, 73],
    "selection": "maximum validation accuracy, then minimum BCE",
    "threshold_candidates": [0.4, 0.45, 0.5, 0.55, 0.6],
    "test_policy": "Freeze configurations, seed ensembles, thresholds and architecture choice before evaluation.",
    "pretrained_source": "Torchvision IMAGENET1K_V1. No smile checkpoints from previous experiments.",
    "doc_constraints": "Original PyTorch training code on GENKI-4K, pretrained weights from another dataset, cited face utilities.",
}


def base_config(architecture):
    scratch = architecture == "scratch_cnn"
    return {
        "architecture": architecture, "seed": 42, "fraction": PROTOCOL["screening"]["fraction_of_training"],
        "color": "rgb", "size": 160, "aligned": True, "margin": 0.12,
        "eye_distance": 0.36, "eye_y": 0.36, "clahe": False, "gamma": 1.0,
        "denoise": False, "augmentation": "basic", "dropout": 0.4,
        "hidden": 128 if scratch or architecture == "mobilenet_v3_small" else 0,
        "tune": "all" if scratch else "last", "update_bn": False,
        "backbone_lr": 0.001 if scratch else 0.0001,
        "head_lr": 0.001, "weight_decay": 0.0001, "batch_size": 32,
    }


def clean_config(summary):
    keys = base_config(summary["config"]["architecture"]).keys()
    return {key: summary["config"][key] for key in keys}


def run_candidates(base, changes, results):
    candidates = []
    for change in changes:
        config = {**base, **change}
        summary = trial(config, PROTOCOL["screening"]["epochs"])
        results[summary["id"]] = summary
        candidates.append(summary)
        atomic_json(ROOT / "screening_results.json", list(results.values()))
    return max(candidates, key=lambda result: score(result["validation"]))


def search_architecture(architecture):
    results = {}
    existing = ROOT / "screening_results.json"
    if existing.exists():
        results = {row["id"]: row for row in json.loads(existing.read_text())}
    base = base_config(architecture)
    selected = run_candidates(base, [
        {"color": color, "size": size} for color in ("gray", "rgb") for size in (96, 160, 224)
    ], results)
    base = clean_config(selected)
    selected = run_candidates(base, [
        {}, *[{"aligned": False, "margin": margin} for margin in (0.06, 0.12, 0.20)],
        *[{"aligned": True, "eye_distance": value} for value in (0.30, 0.40)],
        *[{"aligned": True, "eye_y": value} for value in (0.32, 0.40)],
    ], results)
    base = clean_config(selected)
    selected = run_candidates(base, [
        {}, {"clahe": True}, {"gamma": 0.8}, {"gamma": 1.2}, {"denoise": True},
    ], results)
    base = clean_config(selected)
    selected = run_candidates(base, [
        {}, {"augmentation": "none"}, {"augmentation": "strong"},
    ], results)
    base = clean_config(selected)
    choices = [
        (3e-5, 3e-4, 1e-4, 0.2, 16, "all", False, 128),
        (1e-5, 1e-4, 1e-5, 0.5, 32, "all", True, 0),
        (1e-4, 3e-4, 1e-3, 0.2, 16, "last2", True, 128),
        (3e-5, 1e-3, 1e-4, 0.4, 32, "last2", False, 0),
        (1e-4, 1e-4, 1e-5, 0.5, 16, "head", False, 128),
        (1e-5, 1e-3, 1e-3, 0.4, 32, "all", False, 128),
    ]
    changes = [{}]
    for index, (backbone, head, decay, dropout, batch, tune, bn, hidden) in enumerate(choices):
        if architecture == "scratch_cnn":
            backbone = (3e-4, 1e-3, 3e-3)[index % 3]
            head = backbone
            tune, bn, hidden = "all", False, 128
        changes.append({
            "backbone_lr": backbone, "head_lr": head, "weight_decay": decay,
            "dropout": dropout, "batch_size": batch, "tune": tune,
            "update_bn": bn, "hidden": hidden,
        })
    run_candidates(base, changes, results)
    ranking = sorted(
        [result for result in results.values() if result["config"]["architecture"] == architecture],
        key=lambda result: score(result["validation"]), reverse=True,
    )
    promoted = []
    for result in ranking[:PROTOCOL["promotion"]["candidates_per_architecture"]]:
        config = {**clean_config(result), "fraction": 1.0}
        promoted.append(trial(config, PROTOCOL["promotion"]["epochs"]))
    promoted.sort(key=lambda result: score(result["validation"]), reverse=True)
    finalists = [
        trial(clean_config(result), PROTOCOL["finalists"]["maximum_epochs"])
        for result in promoted[:PROTOCOL["finalists"]["candidates_per_architecture"]]
    ]
    winner = max(finalists, key=lambda result: score(result["validation"]))
    replicates = []
    for seed in PROTOCOL["replication_seeds"]:
        config = {**clean_config(winner), "seed": seed}
        replicates.append(trial(config, PROTOCOL["finalists"]["maximum_epochs"]))
    atomic_json(ROOT / f"{architecture}_selected.json", {
        "winner": winner, "replicates": replicates, "promoted": promoted, "finalists": finalists,
    })
    return replicates


def combine_predictions(replicates, split):
    reference = None
    logits = []
    labels = None
    for result in replicates:
        if split == "validation":
            with np.load(Path(result["directory"]) / "validation_predictions.npz") as prediction:
                images = prediction["images"].tolist()
                current_labels = torch.from_numpy(prediction["labels"])
                current_logits = torch.from_numpy(prediction["logits"])
        else:
            checkpoint = Path(result["directory"]) / "best.pt"
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != result["checkpoint_sha256"]:
                raise ValueError("Selected checkpoint changed after selection.")
            model, _ = load_study_model(checkpoint, "cuda" if torch.cuda.is_available() else "cpu")
            data = StudyDataset("test", result["config"], allow_test=True)
            device = next(model.parameters()).device
            _, current_labels, current_logits = epoch(model, DataLoader(data, batch_size=16), device)
            images = [row["image"] for row in data.rows]
            del model, data
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if reference is not None and (images != reference or not torch.equal(labels, current_labels)):
            raise ValueError("Prediction rows do not match across seeds.")
        reference, labels = images, current_labels
        logits.append(current_logits)
    probability = torch.stack([value.sigmoid() for value in logits]).mean(0)
    return labels, torch.logit(probability, eps=1e-6), reference, logits


def threshold_metrics(labels, logits, threshold):
    result = metrics(labels, logits)
    predicted = logits.sigmoid() >= threshold
    positive = labels.bool()
    tp = int((predicted & positive).sum())
    fp = int((predicted & ~positive).sum())
    fn = int((~predicted & positive).sum())
    result.update({
        "accuracy": float((predicted == positive).float().mean()),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
        "confusion_matrix": [[int((~predicted & ~positive).sum()), fp], [fn, tp]],
    })
    return result


def seal_selection(selected):
    models = {}
    for architecture, replicates in selected.items():
        labels, logits, images, seed_logits = combine_predictions(replicates, "validation")
        candidates = [
            (value, threshold_metrics(labels, logits, value)) for value in PROTOCOL["threshold_candidates"]
        ]
        threshold, result = max(candidates, key=lambda item: (item[1]["accuracy"], -abs(item[0] - 0.5)))
        seed_accuracy = [metrics(labels, value)["accuracy"] for value in seed_logits]
        models[architecture] = {
            "replicates": replicates, "threshold": threshold, "validation": result,
            "validation_at_0_5": metrics(labels, logits),
            "seed_accuracy_mean": float(np.mean(seed_accuracy)),
            "seed_accuracy_std": float(np.std(seed_accuracy, ddof=1)),
            "validation_images_sha256": fingerprint(images),
        }
    preferred = max(models, key=lambda name: score(models[name]["validation"]))
    lock = {
        "models": models, "selected_architecture": preferred,
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256((ROOT / "protocol.json").read_bytes()).hexdigest(),
        "selection_subset": "validation", "time_sealed": time.time(),
    }
    atomic_json(ROOT / "selection_lock.json", lock)
    return lock


def final_evaluation(lock):
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != lock["manifest_sha256"]:
        raise ValueError("Data changed after selection was sealed.")
    results = {}
    with MANIFEST.open(newline="") as source:
        original_test = [row for row in csv.DictReader(source) if row["split"] == "test"]
    for architecture, selected in lock["models"].items():
        labels, logits, images, seed_logits = combine_predictions(selected["replicates"], "test")
        result = threshold_metrics(labels, logits, selected["threshold"])
        result["threshold"] = selected["threshold"]
        result["test_count"] = len(labels)
        result["original_test_count"] = len(original_test)
        result["detection_coverage"] = len(labels) / len(original_test)
        result["correct_count"] = result["confusion_matrix"][0][0] + result["confusion_matrix"][1][1]
        result["correct_over_all_test_images"] = result["correct_count"] / len(original_test)
        result["individual_seed_metrics_at_0_5"] = [metrics(labels, value) for value in seed_logits]
        predicted = logits.sigmoid().numpy() >= selected["threshold"]
        truth = labels.numpy().astype(bool)
        test_groups = {row["image"]: row["group_id"] for row in original_test}
        grouped_indices = {}
        for index, image in enumerate(images):
            grouped_indices.setdefault(test_groups[image], []).append(index)
        groups = list(grouped_indices.values())
        generator = np.random.default_rng(20261205)
        bootstrap = []
        correctness = predicted == truth
        for _ in range(2000):
            indices = np.concatenate([groups[index] for index in generator.integers(len(groups), size=len(groups))])
            bootstrap.append(float(correctness[indices].mean()))
        result["accuracy_95_percent_group_bootstrap_interval"] = np.quantile(bootstrap, [0.025, 0.975]).tolist()
        results[architecture] = result
        with (ROOT / f"{architecture}_test_predictions.csv").open("w", newline="") as target:
            writer = csv.writer(target)
            writer.writerow(("image", "smile", "probability", "prediction"))
            for image, label, probability in zip(images, labels.tolist(), logits.sigmoid().tolist()):
                writer.writerow((image, int(label), probability, int(probability >= selected["threshold"])))
    report = {
        "selected_architecture_by_validation": lock["selected_architecture"],
        "selection_lock_sha256": hashlib.sha256((ROOT / "selection_lock.json").read_bytes()).hexdigest(),
        "results": results,
        "identity_limitation": "No ground-truth identity labels. Exact/near duplicates and SFace-detected cross-partition relatives were excluded.",
    }
    atomic_json(ROOT / "test_results.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(ROOT / "study.lock"), timeout=0):
        if (ROOT / "test_results.json").exists():
            print((ROOT / "test_results.json").read_text())
            return
        audit = json.loads(Path("data/study/audit.json").read_text())
        with MANIFEST.open(newline="") as source:
            rows = list(csv.DictReader(source))
        hashes = [hashlib.sha256((RAW_ROOT / row["image"]).read_bytes()).hexdigest() for row in rows]
        if hashlib.sha256("".join(hashes).encode()).hexdigest() != audit["source_images_sha256"]:
            raise ValueError("Source images changed since audit.")
        protocol = {
            **PROTOCOL, "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
            "audit": audit, "torch_version": str(torch.__version__),
            "torchvision_version": str(torchvision.__version__),
            "numpy_version": str(np.__version__),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "cuda_version": torch.version.cuda,
            "code_sha256": fingerprint({
                name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                for name in ("run_study.py", "study_train.py", "study_model.py", "study_data.py",
                             "audit_data.py", "preprocess_faces.py", "smile_model.py")
            }),
        }
        protocol_path = ROOT / "protocol.json"
        if protocol_path.exists() and json.loads(protocol_path.read_text()) != json.loads(json.dumps(protocol)):
            raise ValueError("Preregistered protocol changed.")
        atomic_json(protocol_path, protocol)
        selection_path = ROOT / "selection_lock.json"
        if selection_path.exists():
            lock = json.loads(selection_path.read_text())
        else:
            selected = {architecture: search_architecture(architecture) for architecture in ARCHITECTURES}
            lock = seal_selection(selected)
        final_evaluation(lock)


if __name__ == "__main__":
    main()
