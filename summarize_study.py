"""Export the sealed experiment results and all candidate settings for review."""

import csv
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("runs/systematic_v1")
OUTPUT = Path("experiments/systematic_v1")
NAMES = {
    "scratch_cnn": "Custom CNN", "mobilenet_v3_small": "MobileNetV3-Small",
    "efficientnet_b0": "EfficientNet-B0", "resnet18": "ResNet18",
}


def main():
    lock_path = ROOT / "selection_lock.json"
    lock = json.loads(lock_path.read_text())
    report = json.loads((ROOT / "test_results.json").read_text())
    if hashlib.sha256(lock_path.read_bytes()).hexdigest() != report["selection_lock_sha256"]:
        raise ValueError("Selection lock differs from the evaluated selection.")
    if hashlib.sha256((ROOT / "protocol.json").read_bytes()).hexdigest() != lock["protocol_sha256"]:
        raise ValueError("Protocol changed after selection.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "protocol.json", OUTPUT / "protocol.json")
    rows = []
    selected_settings = {}
    for architecture, selection in lock["models"].items():
        result = report["results"][architecture]
        rows.append({
            "architecture": architecture,
            "validation_seed_mean": selection["seed_accuracy_mean"],
            "validation_seed_std": selection["seed_accuracy_std"],
            "validation_seed_ensemble_accuracy": selection["validation"]["accuracy"],
            "threshold": selection["threshold"], "test_accuracy": result["accuracy"],
            "test_f1": result["f1"], "test_precision": result["precision"],
            "test_recall": result["recall"], "test_bce": result["loss"],
            "test_correct": result["correct_count"], "test_count": result["test_count"],
            "test_original_count": result["original_test_count"],
            "detection_coverage": result["detection_coverage"],
            "correct_over_all_original_test": result["correct_over_all_test_images"],
            "test_ci_lower": result["accuracy_95_percent_group_bootstrap_interval"][0],
            "test_ci_upper": result["accuracy_95_percent_group_bootstrap_interval"][1],
            "selected_by_validation": architecture == lock["selected_architecture"],
        })
        selected_settings[architecture] = {
            "configuration": selection["replicates"][0]["config"],
            "threshold": selection["threshold"],
            "seed_runs": [{
                "seed": run["config"]["seed"], "best_epoch": run["best_epoch"],
                "epochs_completed": run["epochs_completed"], "validation": run["validation"],
                "checkpoint": str(Path(run["directory"]) / "best.pt"),
                "checkpoint_sha256": run["checkpoint_sha256"],
            } for run in selection["replicates"]],
        }
    with (OUTPUT / "summary.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    candidates = []
    for path in sorted((ROOT / "trials").glob("*/summary.json")):
        trial = json.loads(path.read_text())
        candidates.append({
            "id": trial["id"], **trial["config"],
            "best_epoch": trial["best_epoch"], "epochs_completed": trial["epochs_completed"],
            **{f"validation_{key}": value for key, value in trial["validation"].items()},
            "checkpoint_reload_verified": trial["checkpoint_reload_verified"],
        })
    fields = list(dict.fromkeys(key for row in candidates for key in row))
    with (OUTPUT / "all_trials.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fields)
        writer.writeheader()
        writer.writerows(candidates)
    exported = {
        "selected_architecture_by_validation": lock["selected_architecture"],
        "summary": rows, "settings": selected_settings,
        "trial_count": len(candidates),
        "screening_trial_count": sum(row["fraction"] < 1 for row in candidates),
        "full_data_trial_count": sum(row["fraction"] == 1 for row in candidates),
        "test_results": report,
        "limitations": [
            "Finite staged search, not proof of global optimum.",
            "No ground-truth identity identifiers; SFace grouping is heuristic.",
            "Classifier metrics are conditional on detected faces. Detection coverage is separate.",
            "Historical image-level results use a different development set.",
        ],
    }
    pretrained_hashes = {}
    for name in ("mobilenet_v3_small-047dcff4.pth", "efficientnet_b0_rwightman-7f5810bc.pth", "resnet18-f37072fd.pth"):
        path = Path("data/torch/hub/checkpoints") / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if not digest.startswith(path.stem.rsplit("-", 1)[1]):
            raise ValueError(f"Pretrained checkpoint hash does not match official filename: {name}")
        pretrained_hashes[name] = digest
    exported["pretrained_weight_sha256"] = pretrained_hashes
    exported["genki_archive_sha256"] = hashlib.sha256(Path("data/genki4k.tar").read_bytes()).hexdigest()
    (OUTPUT / "results.json").write_text(json.dumps(exported, indent=2), encoding="utf-8")
    positions = np.arange(len(rows))
    figure, axis = plt.subplots(figsize=(10, 5))
    validation = np.array([row["validation_seed_ensemble_accuracy"] for row in rows]) * 100
    test = np.array([row["test_accuracy"] for row in rows]) * 100
    error = np.array([
        [100 * (row["test_accuracy"] - row["test_ci_lower"]) for row in rows],
        [100 * (row["test_ci_upper"] - row["test_accuracy"]) for row in rows],
    ])
    axis.bar(positions - .18, validation, .36, label="Validation, seed ensemble")
    axis.bar(positions + .18, test, .36, yerr=error, capsize=4, label="Test, group-bootstrap 95% interval")
    axis.set_xticks(positions, [NAMES[row["architecture"]] for row in rows])
    axis.set(ylabel="Accuracy (%)", ylim=(75, 100), title="GENKI-4K validation-selected configurations")
    axis.legend(loc="lower right")
    axis.grid(axis="y", alpha=.2)
    figure.tight_layout()
    figure.savefig(OUTPUT / "accuracy_comparison.png", dpi=180)
    plt.close(figure)
    figure, axes = plt.subplots(1, len(rows), figsize=(14, 3.8))
    for axis, row in zip(axes, rows):
        matrix = report["results"][row["architecture"]]["confusion_matrix"]
        axis.imshow(matrix, cmap="Blues", vmin=0)
        for i in range(2):
            for j in range(2):
                axis.text(j, i, str(matrix[i][j]), ha="center", va="center",
                          color="white" if matrix[i][j] > np.max(matrix) / 2 else "black")
        axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No smile", "Smile"],
                 yticklabels=["No smile", "Smile"], xlabel="Predicted",
                 ylabel="True", title=NAMES[row["architecture"]])
    figure.tight_layout()
    figure.savefig(OUTPUT / "test_confusion_matrices.png", dpi=180)
    plt.close(figure)
    print(json.dumps({"selected": lock["selected_architecture"], "trials": len(candidates), "summary": rows}, indent=2))


if __name__ == "__main__":
    main()
