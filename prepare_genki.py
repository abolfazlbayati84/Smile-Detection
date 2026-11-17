"""Validate the legacy GENKI-4K release and write a stratified split manifest."""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path
from random import Random


def load_records(root):
    labels_path, = root.rglob("labels.txt")
    lines = labels_path.read_text(encoding="utf-8-sig").splitlines()
    images = list(root.rglob("file*.jpg"))
    images_by_name = {path.name: path for path in images}
    if len(lines) != 4000 or len(images) != 4000 or len(images_by_name) != 4000:
        raise ValueError("Expected 4,000 label rows and 4,000 uniquely named JPEGs.")

    records = []
    for index, line in enumerate(lines, start=1):
        fields = line.split()
        if len(fields) != 4 or fields[0] not in {"0", "1"}:
            raise ValueError(f"Invalid label row {index}: {line!r}")
        smile, *pose_fields = fields
        pose = tuple(map(float, pose_fields))
        if not all(map(math.isfinite, pose)):
            raise ValueError(f"Invalid head pose on row {index}.")
        name = f"file{index:04d}.jpg"
        if name not in images_by_name:
            raise ValueError(f"Missing image for row {index}: {name}")
        path = images_by_name[name].relative_to(root).as_posix()
        records.append((path, int(smile), *pose))
    return records


def assign_splits(records, seed):
    random = Random(seed)
    assignments = {}
    for label in (0, 1):
        group = [record for record in records if record[1] == label]
        random.shuffle(group)
        train_end = round(0.8 * len(group))
        validation_end = train_end + round(0.1 * len(group))
        for split, subset in (
            ("train", group[:train_end]),
            ("validation", group[train_end:validation_end]),
            ("test", group[validation_end:]),
        ):
            assignments.update((record[0], split) for record in subset)
    return assignments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Extracted legacy GENKI-4K directory")
    parser.add_argument("--output", type=Path, default=Path("data/genki4k_splits.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        records = load_records(args.root)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    assignments = assign_splits(records, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with args.output.open("w", encoding="utf-8", newline="") as manifest:
        writer = csv.writer(manifest)
        writer.writerow(("image", "smile", "yaw", "pitch", "roll", "split"))
        for record in records:
            split = assignments[record[0]]
            writer.writerow((*record, split))
            counts[split, record[1]] += 1

    for split in ("train", "validation", "test"):
        print(f"{split}: {counts[split, 0]} non-smile, {counts[split, 1]} smile")
    print(f"Wrote {len(records)} records to {args.output}")


if __name__ == "__main__":
    main()
