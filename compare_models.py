"""Compare validation metrics for runs evaluated on identical face images."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/model_comparison.json"))
    args = parser.parse_args()
    reference_images = None
    results = []
    for run in args.runs:
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        manifest = Path(config["manifest"])
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != config["manifest_sha256"]:
            parser.error(f"Manifest changed since training: {run}")
        with manifest.open(encoding="utf-8", newline="") as source:
            images = sorted(
                (row["image"], row["smile"]) for row in csv.DictReader(source)
                if row["split"] == "validation" and row["status"] == "ok"
            )
        if reference_images is None:
            reference_images = images
        if images != reference_images:
            parser.error(f"Validation image sets differ: {run}")
        results.append({
            "run": str(run), "best_epoch": summary.get("best_epoch"),
            "validation_count": len(images), **summary["validation"],
            "checkpoint_reload_verified": summary.get("checkpoint_reload_verified", summary.get("descriptor_reload_verified", False)),
        })
    results.sort(key=lambda result: result["loss"])
    report = {
        "subset": "validation",
        "identical_validation_images_verified": True,
        "selection_metric": "minimum binary cross-entropy",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Run | Accuracy | F1 | Loss | Best epoch")
    for result in results:
        print(f"{result['run']} | {result['accuracy']:.2%} | "
              f"{result['f1']:.2%} | {result['loss']:.5f} | {result['best_epoch']}")


if __name__ == "__main__":
    main()
