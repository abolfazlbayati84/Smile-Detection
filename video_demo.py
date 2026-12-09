"""Run the sealed smile classifier on a video file or a local camera."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import cv2
import torch

from preprocess_faces import detect_faces, load_detector
from study_inference import load_selected_model, predict_face


def annotate_frame(frame, detector, selected):
    """Classify every detected face on the original frame, then draw overlays."""
    predictions = []
    for face in detect_faces(frame, detector):
        try:
            result = predict_face(selected, frame, face)
        except ValueError as error:
            result = {"smile": None, "smile_probability": None, "error": str(error)}
        predictions.append({"box": face[:4].tolist(),
                            "detection_confidence": float(face[-1]), **result})
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    for result in predictions:
        x, y, w, h = result["box"]
        left, top = max(0, min(width - 1, round(x))), max(0, min(height - 1, round(y)))
        right, bottom = max(left, min(width - 1, round(x + w))), max(top, min(height - 1, round(y + h)))
        if result["smile"] is None:
            color, label = (0, 180, 255), "Unclassified"
        else:
            color = (40, 210, 40) if result["smile"] else (50, 80, 240)
            label = f"{'Smile' if result['smile'] else 'No smile'} {result['smile_probability']:.2f}"
        cv2.rectangle(canvas, (left, top), (right, bottom), color, 2)
        cv2.putText(canvas, label, (left, max(48, top - 8)), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
    if not predictions:
        cv2.putText(canvas, "No face detected", (12, 65), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 180, 255), 2)
    return canvas, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--camera", type=int, help="Local camera index, usually 0")
    parser.add_argument("--output", type=Path, help="Optional annotated .mp4 or .avi (silent)")
    parser.add_argument("--log", type=Path, help="Optional per-frame/per-face CSV")
    parser.add_argument("--display", action="store_true", help="Show preview; Q or Escape exits")
    parser.add_argument("--architecture", choices=("scratch_cnn", "mobilenet_v3_small", "efficientnet_b0", "resnet18"))
    parser.add_argument("--selection", type=Path, default=Path("runs/systematic_v1/selection_lock.json"))
    parser.add_argument("--detector", type=Path, default=Path("data/models/face_detection_yunet_2023mar.onnx"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-frames", type=int, help="Optional positive limit")
    args = parser.parse_args()
    if not (args.display or args.output or args.log):
        parser.error("Choose --display, --output or --log.")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive.")
    if args.camera is not None and args.camera < 0:
        parser.error("--camera must be nonnegative.")
    if args.video and not args.video.is_file():
        parser.error("Input video does not exist.")
    paths = [path.resolve() for path in (args.video, args.output, args.log) if path]
    if len(set(paths)) != len(paths):
        parser.error("Input, output and log must be different files.")
    for path in (args.output, args.log):
        if path and path.exists():
            parser.error(f"Output already exists: {path}. Choose a new path.")
    if args.output and args.output.suffix.lower() not in {".mp4", ".avi"}:
        parser.error("Output must end in .mp4 or .avi.")
    torch.set_num_threads(4)
    selected = load_selected_model(args.selection, args.architecture, args.device)
    detector = load_detector(args.detector)
    capture = cv2.VideoCapture(str(args.video) if args.video else args.camera)
    writer, log_handle = None, None
    frames = faces = classified = smiles = no_face = errors = 0
    started = time.monotonic()
    try:
        if not capture.isOpened():
            raise RuntimeError("Cannot open the video/camera.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        if args.log:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            log_handle = args.log.open("x", newline="", encoding="utf-8")
            fields = ("frame", "time_seconds", "face_index", "status", "x", "y", "width", "height",
                      "detection_confidence", "smile_probability", "prediction", "threshold", "error")
            log = csv.DictWriter(log_handle, fields)
            log.writeheader()
        while args.max_frames is None or frames < args.max_frames:
            ok, frame = capture.read()
            if not ok:
                if frames == 0:
                    raise RuntimeError("No readable frames in the video/camera.")
                break
            timestamp = frames / fps if args.video else time.monotonic() - started
            annotated, predictions = annotate_frame(frame, detector, selected)
            if args.output and writer is None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                codec = "mp4v" if args.output.suffix.lower() == ".mp4" else "MJPG"
                writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*codec), fps,
                                         (frame.shape[1], frame.shape[0]))
                if not writer.isOpened():
                    raise RuntimeError("Cannot create output video with this codec/path.")
            faces += len(predictions)
            no_face += not predictions
            for index, result in enumerate(predictions):
                valid = result["smile"] is not None
                classified += valid
                errors += not valid
                smiles += valid and result["smile"]
                if args.log:
                    log.writerow({"frame": frames, "time_seconds": timestamp, "face_index": index,
                                  "status": "ok" if valid else "invalid_face",
                                  **dict(zip(("x", "y", "width", "height"), result["box"])),
                                  "detection_confidence": result["detection_confidence"],
                                  "smile_probability": result["smile_probability"],
                                  "prediction": int(result["smile"]) if valid else "",
                                  "threshold": selected["threshold"], "error": result.get("error", "")})
            if args.log and not predictions:
                log.writerow({"frame": frames, "time_seconds": timestamp, "status": "no_face",
                              "threshold": selected["threshold"]})
            frames += 1
            elapsed = time.monotonic() - started
            cv2.putText(annotated, f"{selected['architecture']} | threshold {selected['threshold']:.2f} | {frames / elapsed:.1f} processing FPS",
                        (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
            if writer:
                writer.write(annotated)
            if args.display:
                cv2.imshow("Smile detection - Q to exit", annotated)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            if frames % 100 == 0:
                print(f"Processed {frames} frames", flush=True)
    finally:
        capture.release()
        if writer:
            writer.release()
        if log_handle:
            log_handle.close()
        if args.display:
            cv2.destroyAllWindows()
    print(json.dumps({"architecture": selected["architecture"], "threshold": selected["threshold"],
                      "frames": frames, "face_observations": faces, "classified": classified,
                      "smile_observations": smiles, "frames_without_faces": no_face,
                      "invalid_faces": errors, "processing_seconds": time.monotonic() - started}, indent=2))


if __name__ == "__main__":
    main()
