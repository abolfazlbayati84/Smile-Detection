"""Direct-source face preprocessing with split-specific, fingerprinted caches."""

import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from filelock import FileLock
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from preprocess_faces import align_face, crop_face


MANIFEST = Path("data/study/audited_faces.csv")
RAW_ROOT = Path("data/genki4k")
CACHE = Path("data/study/cache")
PREPROCESSING_KEYS = ("color", "size", "aligned", "margin", "eye_distance", "eye_y", "clahe", "gamma", "denoise")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def rasterize(row, config):
    source = RAW_ROOT / row["image"]
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["source_sha256"]:
        raise ValueError(f"Source image changed after audit: {source}")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable source: {source}")
    face = np.array([
        *[float(row[key]) for key in ("x", "y", "width", "height")],
        *[float(row[f"landmark_{i}_{axis}"]) for i in range(5) for axis in ("x", "y")],
        float(row["confidence"]),
    ], dtype=np.float32)
    return preprocess_image(image, face, config)


def preprocess_image(image, face, config):
    """Prepare a BGR source frame for both dataset training and later inference."""
    if config["color"] == "gray":
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if config["aligned"]:
        image = align_face(image, face, config["size"], config["eye_distance"], config["eye_y"])
    else:
        image = crop_face(image, face, config["size"], config["margin"])
    if config["clahe"]:
        equalizer = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        if image.ndim == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = equalizer.apply(lab[:, :, 0])
            image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            image = equalizer.apply(image)
    if config["gamma"] != 1:
        table = np.round((np.arange(256) / 255) ** config["gamma"] * 255).astype(np.uint8)
        image = cv2.LUT(image, table)
    if config["denoise"]:
        image = cv2.GaussianBlur(image, (3, 3), 0.5)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image = image[:, :, None]
    return image


class StudyDataset(Dataset):
    def __init__(self, split, config, allow_test=False):
        if split == "test" and not allow_test:
            raise ValueError("Test loading requires the final evaluation entry point.")
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unsupported split: {split}")
        with MANIFEST.open(newline="", encoding="utf-8") as source:
            self.rows = [row for row in csv.DictReader(source) if row["split"] == split and row["status"] == "ok"]
        if not self.rows:
            raise ValueError(f"Empty split: {split}")
        self.augmentation = config["augmentation"] if split == "train" else "none"
        self.split = split
        self.labels = torch.tensor([int(row["smile"]) for row in self.rows], dtype=torch.float32)
        self.indices = list(range(len(self.rows)))
        preprocessing = {key: config[key] for key in PREPROCESSING_KEYS}
        key = fingerprint({
            "manifest": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
            "preprocessing": preprocessing, "split": split, "version": 1,
            "code": hashlib.sha256(Path(__file__).read_bytes() + Path("preprocess_faces.py").read_bytes()).hexdigest(),
        })
        CACHE.mkdir(parents=True, exist_ok=True)
        path = CACHE / f"{key}.npy"
        with FileLock(str(path) + ".lock"):
            if not path.exists():
                channels = 3 if config["color"] == "rgb" else 1
                temporary = path.with_suffix(".tmp")
                array = np.lib.format.open_memmap(
                    temporary, mode="w+", dtype=np.uint8,
                    shape=(len(self.rows), config["size"], config["size"], channels),
                )
                for index, row in enumerate(self.rows):
                    array[index] = rasterize(row, config)
                array.flush()
                del array
                temporary.replace(path)
        self.images = np.load(path, mmap_mode="r")
        self.sample_fingerprint = fingerprint([row["image"] for row in self.rows])

    def screening_subset(self, fraction, seed=1907):
        generator = torch.Generator().manual_seed(seed)
        chosen = []
        for label in (0, 1):
            indices = torch.nonzero(self.labels == label).flatten()
            indices = indices[torch.randperm(len(indices), generator=generator)]
            chosen.extend(indices[:max(1, round(len(indices) * fraction))].tolist())
        self.indices = sorted(chosen)
        return self

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        index = self.indices[index]
        image = torch.from_numpy(self.images[index].astype(np.float32)).permute(2, 0, 1) / 255
        if self.augmentation != "none":
            if torch.rand(()) < 0.5:
                image = image.flip(-1)
            image = (image + (torch.rand(()) - 0.5) * 0.1).clamp(0, 1)
        if self.augmentation == "strong":
            image = TF.rotate(
                image, float((torch.rand(()) - 0.5) * 16),
                interpolation=InterpolationMode.BILINEAR, fill=0.5,
            )
            image = TF.adjust_contrast(image, float(0.8 + torch.rand(()) * 0.4))
            if image.shape[0] == 3:
                image = TF.adjust_saturation(image, float(0.8 + torch.rand(()) * 0.4))
            if torch.rand(()) < 0.2:
                image = TF.gaussian_blur(image, 3, 0.5)
        return image, self.labels[index]
