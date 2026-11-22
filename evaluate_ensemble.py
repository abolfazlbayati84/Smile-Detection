"""Evaluate a fixed equal-weight ensemble on the validation subset."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from ensemble_model import load_ensemble
from train_baseline import FaceDataset, run_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("runs/baseline_aligned"))
    parser.add_argument("--efficientnet", type=Path, default=Path("runs/finetune_efficientnet_b0"))
    parser.add_argument("--resnet", type=Path, default=Path("runs/finetune_resnet18"))
    parser.add_argument("--output", type=Path, default=Path("runs/ensemble_aligned"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    model_specs = []
    configs = []
    for kind, run in (("baseline", args.baseline), ("finetuned", args.efficientnet), ("finetuned", args.resnet)):
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        configs.append(config)
        checkpoint = run / "best.pt"
        model_specs.append({
            "kind": kind, "checkpoint": str(checkpoint),
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        })
    if len({config["manifest_sha256"] for config in configs}) != 1:
        parser.error("All ensemble members must use the same dataset manifest.")
    manifest = Path(configs[0]["manifest"])
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != configs[0]["manifest_sha256"]:
        parser.error("Manifest changed since training.")
    validation = FaceDataset(manifest, "validation")
    args.output.mkdir(parents=True, exist_ok=False)
    descriptor = {
        "models": model_specs, "aggregation": "equal mean of sigmoid probabilities",
        "preprocessing": configs[0]["preprocessing"], "threshold": 0.5,
    }
    descriptor_path = args.output / "ensemble.json"
    descriptor_path.write_text(json.dumps(descriptor, indent=2), encoding="utf-8")
    model, _ = load_ensemble(descriptor_path)
    metrics = run_epoch(model, DataLoader(validation, batch_size=32), nn.BCEWithLogitsLoss(), "cpu")
    summary = {
        "validation": metrics, "validation_count": len(validation),
        "descriptor_reload_verified": True, "weights": "equal, fixed before comparison",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    config = {
        "manifest": str(manifest), "manifest_sha256": configs[0]["manifest_sha256"],
        "preprocessing": configs[0]["preprocessing"],
        "architecture": "equal_probability_ensemble",
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
