"""Detect and crop GENKI-4K faces while keeping the original split assignments."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


FACE_SIZE = 96


def load_detector(model):
    if not model.is_file():
        raise FileNotFoundError(f"Download the YuNet model first: {model}")
    return cv2.FaceDetectorYN.create(str(model), "", (320, 320), 0.9, 0.3, 5000)


def detect_faces(image, detector):
    height, width = image.shape[:2]
    # Bound face sizes for YuNet while preserving the original aspect ratio.
    scale = 320 / max(height, width)
    resized = cv2.resize(image, (round(width * scale), round(height * scale)))
    detector.setInputSize((resized.shape[1], resized.shape[0]))
    _, faces = detector.detect(resized)
    if faces is None:
        return []
    faces[:, :14] /= scale
    return faces


def crop_face(gray, box, size=FACE_SIZE, margin=0.12):
    x, y, width, height = map(float, box[:4])
    side = max(1, round((1 + 2 * margin) * max(width, height)))
    left = round(x + width / 2 - side / 2)
    top = round(y + height / 2 - side / 2)
    # Padding keeps the square crop's geometry at image boundaries.
    padding = max(0, -left, -top, left + side - gray.shape[1], top + side - gray.shape[0])
    padded = cv2.copyMakeBorder(gray, padding, padding, padding, padding, cv2.BORDER_REPLICATE)
    face = padded[top + padding:top + padding + side, left + padding:left + padding + side]
    interpolation = cv2.INTER_AREA if max(face.shape) > size else cv2.INTER_LINEAR
    return cv2.resize(face, (size, size), interpolation=interpolation)


def alignment_matrix(face, size=FACE_SIZE, eye_distance=0.36, eye_y=0.36):
    """Map the two eye centers to a horizontal line with a similarity transform."""
    eyes = np.asarray(face[4:8], dtype=np.float64).reshape(2, 2)
    eyes = eyes[np.argsort(eyes[:, 0])]
    delta = eyes[1] - eyes[0]
    squared_distance = float(delta @ delta)
    if not np.isfinite(eyes).all() or squared_distance < 1:
        raise ValueError("Eye landmarks are non-finite or too close together.")
    target_left = np.array([0.5 - eye_distance / 2, eye_y]) * size
    target_distance = eye_distance * size
    a, b = target_distance * delta / squared_distance
    rotation_scale = np.array([[a, b], [-b, a]])
    translation = target_left - rotation_scale @ eyes[0]
    return np.column_stack((rotation_scale, translation))


def align_face(gray, face, size=FACE_SIZE, eye_distance=0.36, eye_y=0.36):
    return cv2.warpAffine(
        gray, alignment_matrix(face, size, eye_distance, eye_y), (size, size),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )


def prepare_faces(root, manifest, output, model, align=False):
    detector = load_detector(model)
    crop_dir = output / "faces"
    crop_dir.mkdir(parents=True, exist_ok=True)
    totals = Counter()
    destination = output / "faces.csv"
    pending = output / "faces.csv.tmp"
    with manifest.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        with pending.open("w", encoding="utf-8", newline="") as target:
            landmark_fields = [f"landmark_{index}_{axis}" for index in range(5) for axis in ("x", "y")]
            writer = csv.DictWriter(target, [
                *reader.fieldnames, "crop", "status", "confidence", "detections",
                "x", "y", "width", "height", "preprocessing", *landmark_fields,
            ])
            writer.writeheader()
            for row in reader:
                image = root / row["image"]
                color = cv2.imdecode(np.frombuffer(image.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
                crop_path = ""
                status = "unreadable"
                metadata = {"preprocessing": "yunet_eye_aligned" if align else "yunet_square"}
                if color is not None:
                    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
                    boxes = detect_faces(color, detector)
                    metadata["detections"] = len(boxes)
                    status = "no_face"
                    if len(boxes):
                        box = max(boxes, key=lambda box: float(box[-1]))
                        metadata.update(zip(("x", "y", "width", "height"), map(float, box[:4])))
                        metadata["confidence"] = float(box[-1])
                        metadata.update(zip(landmark_fields, map(float, box[4:14])))
                        try:
                            face = align_face(gray, box) if align else crop_face(gray, box)
                        except ValueError:
                            status = "invalid_landmarks"
                        else:
                            crop_path = f"faces/{image.stem}.png"
                            ok, encoded = cv2.imencode(".png", face)
                            if not ok:
                                raise RuntimeError(f"Could not encode crop for {image}")
                            (output / crop_path).write_bytes(encoded.tobytes())
                            status = "ok"
                writer.writerow({**row, "crop": crop_path, "status": status, **metadata})
                totals[row["split"], row["smile"], status] += 1
    pending.replace(destination)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/genki4k"))
    parser.add_argument("--manifest", type=Path, default=Path("data/genki4k_splits.csv"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--align", action="store_true", help="Align eyes with a similarity transform")
    parser.add_argument("--model", type=Path, default=Path("data/models/face_detection_yunet_2023mar.onnx"))
    args = parser.parse_args()
    output = args.output or Path("data/preprocessed_aligned" if args.align else "data/preprocessed_yunet")
    totals = prepare_faces(args.root, args.manifest, output, args.model, align=args.align)
    for (split, smile, status), count in sorted(totals.items()):
        print(f"{split}, smile={smile}, {status}: {count}")


if __name__ == "__main__":
    main()
