"""Detect and crop GENKI-4K faces while keeping the original split assignments."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


FACE_SIZE = 96


def load_detector():
    cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade))
    if detector.empty():
        raise RuntimeError(f"Could not load face detector: {cascade}")
    return detector


def detect_faces(gray, detector):
    return detector.detectMultiScale(
        cv2.equalizeHist(gray), scaleFactor=1.05, minNeighbors=4, minSize=(20, 20)
    )


def crop_face(gray, box):
    x, y, width, height = map(int, box)
    margin = round(0.12 * max(width, height))
    top = max(0, y - margin)
    left = max(0, x - margin)
    bottom = min(gray.shape[0], y + height + margin)
    right = min(gray.shape[1], x + width + margin)
    face = gray[top:bottom, left:right]
    interpolation = cv2.INTER_AREA if max(face.shape) > FACE_SIZE else cv2.INTER_LINEAR
    return cv2.resize(face, (FACE_SIZE, FACE_SIZE), interpolation=interpolation)


def prepare_faces(root, manifest, output):
    detector = load_detector()
    crop_dir = output / "faces"
    crop_dir.mkdir(parents=True, exist_ok=True)
    totals = Counter()
    destination = output / "faces.csv"
    pending = output / "faces.csv.tmp"
    with manifest.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        with pending.open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, [*reader.fieldnames, "crop", "status"])
            writer.writeheader()
            for row in reader:
                image = root / row["image"]
                gray = cv2.imdecode(np.frombuffer(image.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
                crop_path = ""
                status = "unreadable"
                if gray is not None:
                    boxes = detect_faces(gray, detector)
                    status = "no_face"
                    if len(boxes):
                        box = max(boxes, key=lambda box: int(box[2]) * int(box[3]))
                        face = crop_face(gray, box)
                        crop_path = f"faces/{image.stem}.png"
                        ok, encoded = cv2.imencode(".png", face)
                        if not ok:
                            raise RuntimeError(f"Could not encode crop for {image}")
                        (output / crop_path).write_bytes(encoded.tobytes())
                        status = "ok"
                writer.writerow({**row, "crop": crop_path, "status": status})
                totals[row["split"], row["smile"], status] += 1
    pending.replace(destination)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/genki4k"))
    parser.add_argument("--manifest", type=Path, default=Path("data/genki4k_splits.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/preprocessed"))
    args = parser.parse_args()
    totals = prepare_faces(args.root, args.manifest, args.output)
    for (split, smile, status), count in sorted(totals.items()):
        print(f"{split}, smile={smile}, {status}: {count}")


if __name__ == "__main__":
    main()
