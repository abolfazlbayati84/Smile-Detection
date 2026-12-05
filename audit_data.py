"""Audit duplicate/face-similar images and protect the original test partition."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


ROOT = Path("data/genki4k")
SOURCE = Path("data/preprocessed_aligned/faces.csv")
OUTPUT = Path("data/study")
RECOGNIZER = Path("data/models/face_recognition_sface_2021dec.onnx")
IDENTITY_THRESHOLD = 0.45


def connected_groups(count, pairs):
    parents = list(range(count))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for left, right in pairs:
        left, right = find(left), find(right)
        parents[max(left, right)] = min(left, right)
    return [find(index) for index in range(count)]


def protect_partitions(rows, groups):
    memberships = {}
    for row, group in zip(rows, groups):
        memberships.setdefault(group, set()).add(row["split"])
    result = []
    for row, group in zip(rows, groups):
        original = row["split"]
        splits = memberships[group]
        excluded = (
            original != "test" and "test" in splits
            or original == "train" and "validation" in splits
        )
        result.append({
            **row, "original_split": original, "group_id": group,
            "split": "excluded" if excluded else original,
            "exclusion_reason": "cross_partition_similarity" if excluded else "",
        })
    return result


def main():
    cv2.setNumThreads(4)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with SOURCE.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER), "")
    hashes = {}
    exact_pairs = []
    embeddings = []
    indices = []
    thumbnails = []
    perceptual_hashes = []
    raw_hashes = []
    for index, row in enumerate(rows):
        data = (ROOT / row["image"]).read_bytes()
        raw_hashes.append(hashlib.sha256(data).hexdigest())
        color = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if color is None:
            raise ValueError(f"Unreadable source image: {row['image']}")
        digest = hashlib.sha256(str(color.shape).encode() + color.tobytes()).hexdigest()
        if digest in hashes:
            exact_pairs.append((hashes[digest], index))
        hashes.setdefault(digest, index)
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (32, 32)).astype(np.float32) / 255
        thumbnails.append(small)
        spectrum = cv2.dct(small)[:8, :8].flatten()[1:]
        bits = spectrum > np.median(spectrum)
        perceptual_hashes.append(sum(int(bit) << bit_index for bit_index, bit in enumerate(bits)))
        if row["status"] == "ok":
            face = np.array([
                *[float(row[key]) for key in ("x", "y", "width", "height")],
                *[float(row[f"landmark_{i}_{axis}"]) for i in range(5) for axis in ("x", "y")],
                float(row["confidence"]),
            ], dtype=np.float32)
            aligned = recognizer.alignCrop(color, face)
            feature = recognizer.feature(aligned).flatten()
            feature /= max(float(np.linalg.norm(feature)), 1e-12)
            embeddings.append(feature)
            indices.append(index)
        if (index + 1) % 500 == 0:
            print(f"Audited {index + 1}/{len(rows)} source images", flush=True)
    embeddings = np.asarray(embeddings, dtype=np.float32)
    similarities = embeddings @ embeddings.T
    face_pairs = []
    scored_pairs = []
    for left, right in zip(*np.where(np.triu(similarities >= IDENTITY_THRESHOLD, 1))):
        a, b = indices[left], indices[right]
        score = float(similarities[left, right])
        face_pairs.append((a, b))
        scored_pairs.append((a, b, "face_similarity", score))
    phashes = np.asarray(perceptual_hashes, dtype=np.uint64)
    near_pairs = []
    for left in range(len(rows)):
        distances = np.bitwise_count(phashes[left] ^ phashes[left + 1:])
        for offset in np.flatnonzero(distances <= 4):
            right = left + 1 + int(offset)
            correlation = float(np.corrcoef(thumbnails[left].flatten(), thumbnails[right].flatten())[0, 1])
            if correlation >= 0.995:
                near_pairs.append((left, right))
                scored_pairs.append((left, right, "near_duplicate", correlation))
    groups = connected_groups(len(rows), exact_pairs + near_pairs + face_pairs)
    filtered = protect_partitions(rows, groups)
    for row, digest in zip(filtered, raw_hashes):
        row["source_sha256"] = digest
    kept = {}
    for row in filtered:
        if row["split"] != "excluded":
            kept.setdefault(row["group_id"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in kept.values())
    assert [row["image"] for row in filtered if row["split"] == "test"] == [
        row["image"] for row in rows if row["split"] == "test"
    ]
    with (OUTPUT / "audited_faces.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, list(filtered[0]))
        writer.writeheader()
        writer.writerows(filtered)
    with (OUTPUT / "similarity_pairs.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(("image_a", "image_b", "split_a", "split_b", "kind", "score"))
        for left, right, kind, score in sorted(scored_pairs, key=lambda pair: -pair[3]):
            writer.writerow((rows[left]["image"], rows[right]["image"], rows[left]["split"], rows[right]["split"], kind, score))
        for left, right in exact_pairs:
            writer.writerow((rows[left]["image"], rows[right]["image"], rows[left]["split"], rows[right]["split"], "exact_duplicate", 1))
    report = {
        "source_manifest_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "source_images_sha256": hashlib.sha256("".join(raw_hashes).encode()).hexdigest(),
        "recognizer_sha256": hashlib.sha256(RECOGNIZER.read_bytes()).hexdigest(),
        "identity_cosine_threshold": IDENTITY_THRESHOLD,
        "exact_duplicate_pairs": len(exact_pairs), "near_duplicate_pairs": len(near_pairs),
        "face_similarity_pairs": len(face_pairs),
        "usable_counts": dict(Counter(row["split"] for row in filtered if row["status"] == "ok")),
        "all_counts": dict(Counter(row["split"] for row in filtered)),
        "original_test_membership_preserved": True,
        "retained_groups_cross_partitions": 0,
        "identity_limitation": "SFace grouping is heuristic. Ground-truth person identifiers are unavailable.",
        "policy": "Keep original test images. Exclude development relatives of test and training relatives of validation.",
    }
    (OUTPUT / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(OUTPUT / "face_embeddings.npz", features=embeddings, indices=indices)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
