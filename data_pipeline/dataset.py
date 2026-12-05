"""Lazy paired crops, identical geometry and deterministic ImageNet normalization."""

import hashlib
import json
import random
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from .labels import (
    CLASS_MAPPING,
    CONTRACT_ID,
    IGNORE_INDEX,
    IMAGENET_MEAN,
    IMAGENET_STD,
    remap_mask,
)
from .splits import (
    PARTITIONS,
    assign_ownership,
    evaluation_coordinates,
    ownership_mask,
    validate_scene_isolation,
)


def normalize_rgb(rgb):
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected uint8 RGB HxWx3 data")
    tensor = torch.from_numpy(np.array(rgb.transpose(2, 0, 1), copy=True)).to(torch.float32).div_(255)
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32)[:, None, None]
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32)[:, None, None]
    return (tensor - mean) / std


def augment_pair(rgb, mask, *, horizontal=False, vertical=False, quarter_turns=0):
    if horizontal:
        rgb, mask = np.flip(rgb, 1), np.flip(mask, 1)
    if vertical:
        rgb, mask = np.flip(rgb, 0), np.flip(mask, 0)
    if quarter_turns:
        rgb, mask = np.rot90(rgb, quarter_turns), np.rot90(mask, quarter_turns)
    return np.ascontiguousarray(rgb), np.ascontiguousarray(mask)


def safe_cross_entropy(logits, target):
    """For future callers: all-ignored evaluation batches yield zero, never NaN."""
    if logits.ndim != 4 or logits.shape[1] != 3 or target.dtype != torch.long:
        raise ValueError("Expected three-channel logits and int64 segmentation masks")
    if target.shape != (logits.shape[0], *logits.shape[2:]) or not torch.isin(target, torch.tensor([0, 1, 2, 255], device=target.device)).all():
        raise ValueError("Invalid target shape or class IDs")
    if torch.any(target != IGNORE_INDEX):
        return F.cross_entropy(logits, target, ignore_index=IGNORE_INDEX)
    return logits.sum() * 0.0


def validate_manifest(manifest):
    if manifest.get("schema_version") != 1 or manifest.get("label_contract") != CONTRACT_ID:
        raise ValueError("Unsupported manifest or unverified label contract")
    if (manifest.get("mapping") != {str(k): v for k, v in CLASS_MAPPING.items()}
            or manifest.get("ignore_index") != 255 or manifest.get("patch_size") != 128):
        raise ValueError("Manifest mapping, ignore index or patch size is inconsistent")
    assignments = manifest["scene_assignments"]
    validate_scene_isolation(assignments, manifest.get("duplicate_scene_groups", []))
    seen = set()
    for record in manifest["records"]:
        if record["scene"] not in assignments or record["partition"] != assignments[record["scene"]]:
            raise ValueError("A source scene crosses partitions")
        if record["image"] in seen:
            raise ValueError("Duplicate image record in manifest")
        seen.add(record["image"])
        x0, y0, x1, y1 = record["box"]
        if ([x1 - x0, y1 - y0] != record["size"] or min(record["size"]) < 128
                or any(value % 128 for value in record["size"])):
            raise ValueError("Invalid source geometry in manifest")
        if not record.get("owned_rectangles") and record["owned_counts"][:3] != [0, 0, 0]:
            raise ValueError("Invalid source-pixel ownership")
    expected = [dict(record) for record in manifest["records"]]
    assign_ownership(expected)
    if any(a["owned_rectangles"] != b["owned_rectangles"] for a, b in zip(expected, manifest["records"])):
        raise ValueError("Manifest source-pixel ownership is inconsistent")
    duplicates = {}
    for record in manifest["records"]:
        if "decoded_image_sha256" in record:
            duplicates.setdefault(record["decoded_image_sha256"], set()).add(record["scene"])
    validate_scene_isolation(assignments, list(duplicates.values()))
    return manifest


def read_manifest(path):
    return validate_manifest(json.loads(Path(path).read_text(encoding="utf-8")))


class PotsdamDataset(Dataset):
    """Train: one random crop/source/epoch by default. Val/test: owned fixed grid.

    At most two decoded 512x512 pairs are cached per worker. `set_epoch` must be
    called before creating each iterator; loaders do not use persistent workers.
    """

    rgb_transform = None

    def __init__(self, dataset_root, manifest, partition, *, seed=42, patch_size=128,
                 samples_per_image=1, augment=True, cache_size=2):
        if partition not in PARTITIONS:
            raise ValueError("Partition must be train, val or test")
        if patch_size != 128 or samples_per_image < 1 or cache_size < 0:
            raise ValueError("Use 128x128 crops, positive samples_per_image and nonnegative cache_size")
        self.root = Path(dataset_root).resolve()
        self.manifest = read_manifest(manifest) if not isinstance(manifest, dict) else validate_manifest(manifest)
        if self.manifest.get("label_contract") != CONTRACT_ID:
            raise ValueError("Unverified label contract")
        self.partition, self.seed, self.epoch = partition, int(seed), 0
        self.patch_size, self.samples_per_image = patch_size, int(samples_per_image)
        self.augment = bool(augment and partition == "train")
        self.cache_size, self._cache = cache_size, OrderedDict()
        candidates = [r for r in self.manifest["records"] if r["partition"] == partition]
        self.excluded_all_ignored = [r["image"] for r in candidates if not any(r["raw_counts"][:3])]
        self.records = [r for r in candidates if any(r["raw_counts"][:3])] if partition == "train" else candidates
        if not self.records:
            raise ValueError(f"No supervised source images available for {partition}")
        self.coordinates = []
        if partition != "train":
            self.coordinates = [(index, xy) for index, record in enumerate(self.records)
                                for xy in evaluation_coordinates(record, patch_size)]
            if not self.coordinates:
                raise ValueError(f"No owned evaluation pixels for {partition}")

    def set_epoch(self, epoch):
        if int(epoch) < 0:
            raise ValueError("Epoch must be nonnegative")
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.records) * self.samples_per_image if self.partition == "train" else len(self.coordinates)

    def _path(self, relative):
        path = (self.root / relative).resolve()
        if self.root not in path.parents:
            raise ValueError(f"Manifest path escapes dataset root: {relative}")
        return path

    def _load(self, record):
        key = record["image"]
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        try:
            with Image.open(self._path(record["image"])) as image:
                image.load()
                if image.mode != "RGB":
                    raise ValueError("Expected RGB image; BGR conversion is never used")
                rgb = np.array(image, dtype=np.uint8)
            with Image.open(self._path(record["mask"])) as image:
                image.load()
                if image.mode != "L":
                    raise ValueError("Expected an 8-bit grayscale raw-ID mask")
                raw = np.array(image, dtype=np.uint8)
            if rgb.shape[:2] != raw.shape or list((rgb.shape[1], rgb.shape[0])) != record["size"]:
                raise ValueError("Image/mask or manifest dimensions disagree")
            remap_mask(raw)  # Validate every original ID before selecting a crop.
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot load paired source {key}: {error}") from error
        if self.cache_size:
            self._cache[key] = (rgb, raw)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return rgb, raw

    def raw_sample(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        record_index = index // self.samples_per_image if self.partition == "train" else self.coordinates[index][0]
        record = self.records[record_index]
        rgb, source = self._load(record)
        token = f"{self.seed}:{self.epoch}:{index}:{record['image']}".encode()
        rng = random.Random(int.from_bytes(hashlib.sha256(token).digest()[:8], "big"))
        size = self.patch_size
        if self.partition == "train":
            height, width = source.shape
            if min(height, width) < size:
                raise ValueError("Source image is smaller than 128x128")
            xy = None
            for _ in range(12):
                x, y = rng.randrange(width - size + 1), rng.randrange(height - size + 1)
                if np.any(remap_mask(source[y:y + size, x:x + size]) != IGNORE_INDEX):
                    xy = (x, y)
                    break
            if xy is None:
                # The fixed tiling covers the whole source, so sparse supervision
                # cannot be missed forever by bounded random retries.
                grid = [(x, y) for y in range(0, height - size + 1, size)
                        for x in range(0, width - size + 1, size)]
                rng.shuffle(grid)
                xy = next(((x, y) for x, y in grid
                           if np.any(remap_mask(source[y:y + size, x:x + size]) != IGNORE_INDEX)), None)
            if xy is None:
                raise ValueError(f"All pixels ignored in training source {record['image']}; regenerate the manifest")
        else:
            xy = self.coordinates[index][1]
        x, y = xy
        crop = rgb[y:y + size, x:x + size].copy()
        target = remap_mask(source[y:y + size, x:x + size])
        if self.partition != "train":
            valid = ownership_mask(record)[y:y + size, x:x + size]
            target[~valid] = IGNORE_INDEX
        geometry = {"horizontal": False, "vertical": False, "quarter_turns": 0}
        if self.augment:
            geometry = {"horizontal": rng.random() < 0.5, "vertical": rng.random() < 0.5,
                        "quarter_turns": rng.randrange(4)}
            crop, target = augment_pair(crop, target, **geometry)
            if self.rgb_transform is not None:
                crop = self.rgb_transform(crop, rng)
        return crop, target, {"image": record["image"], "scene": record["scene"],
                              "xy": list(xy), "geometry": geometry, "partition": self.partition}

    def __getitem__(self, index):
        rgb, target, _ = self.raw_sample(index)
        return normalize_rgb(rgb), torch.from_numpy(np.array(target, dtype=np.int64, copy=True))
