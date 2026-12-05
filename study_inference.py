"""Use validation-selected seed ensembles with their exact input preprocessing."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from preprocess_faces import detect_faces, load_detector
from study_data import PREPROCESSING_KEYS, preprocess_image
from study_model import load_study_model


def load_selected_model(selection_path=Path("runs/systematic_v1/selection_lock.json"),
                        architecture=None, device="auto"):
    selection = json.loads(Path(selection_path).read_text(encoding="utf-8"))
    architecture = architecture or selection["selected_architecture"]
    chosen = selection["models"][architecture]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    models = []
    config = chosen["replicates"][0]["config"]
    for run in chosen["replicates"]:
        checkpoint = Path(run["directory"]) / "best.pt"
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != run["checkpoint_sha256"]:
            raise ValueError(f"Selected model checkpoint changed: {checkpoint}")
        if any(run["config"][key] != config[key] for key in PREPROCESSING_KEYS):
            raise ValueError("Ensemble members use different preprocessing.")
        model, _ = load_study_model(checkpoint, device)
        models.append(model)
    if not models:
        raise ValueError("No models in the selected ensemble.")
    return {
        "architecture": architecture, "models": models,
        "config": config, "threshold": chosen["threshold"], "device": device,
    }


def predict_face(selected, bgr_image, face):
    if bgr_image.dtype != np.uint8 or bgr_image.ndim != 3 or bgr_image.shape[2] != 3:
        raise ValueError("Expected an OpenCV BGR uint8 source image.")
    prepared = preprocess_image(bgr_image, face, selected["config"])
    tensor = torch.from_numpy(prepared.astype(np.float32)).permute(2, 0, 1).unsqueeze(0) / 255
    tensor = tensor.to(selected["device"])
    with torch.inference_mode():
        probability = torch.stack([model(tensor).sigmoid() for model in selected["models"]]).mean().item()
    return {
        "smile_probability": probability,
        "smile": probability >= selected["threshold"],
        "threshold": selected["threshold"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--architecture", choices=("scratch_cnn", "mobilenet_v3_small", "efficientnet_b0", "resnet18"))
    parser.add_argument("--selection", type=Path, default=Path("runs/systematic_v1/selection_lock.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    torch.set_num_threads(4)
    image = cv2.imdecode(np.frombuffer(args.image.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        parser.error("Could not decode the input image.")
    selected = load_selected_model(args.selection, args.architecture, args.device)
    detector = load_detector(Path("data/models/face_detection_yunet_2023mar.onnx"))
    faces = detect_faces(image, detector)
    predictions = []
    for face in faces:
        predictions.append({
            "box": face[:4].tolist(), "detection_confidence": float(face[-1]),
            **predict_face(selected, image, face),
        })
    print(json.dumps({"architecture": selected["architecture"], "faces": predictions}, indent=2))


if __name__ == "__main__":
    main()
