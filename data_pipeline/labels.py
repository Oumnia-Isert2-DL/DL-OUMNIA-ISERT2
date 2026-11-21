"""The mirror's verified raw-ID contract and the project's three target classes."""

import numpy as np

IGNORE_INDEX = 255
CONTRACT_ID = "earth-adapter-isprs-raw-ids-1-to-6-v1"
SOURCE_CLASSES = ("impervious_surface", "building", "low_vegetation", "tree", "car", "clutter")
CLASS_NAMES = ("Buildings", "Vegetation", "Roads / paved surfaces")
CLASS_COLORS = ((39, 118, 210), (40, 166, 90), (136, 143, 153))
CLASS_MAPPING = {1: 2, 2: 0, 3: 1, 4: 1, 5: IGNORE_INDEX, 6: IGNORE_INDEX}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TARGET_IDS = (0, 1, 2, IGNORE_INDEX)


def remap_mask(mask):
    """Return a new int64 mask. Unknown IDs fail; source zero/255 mean ignore."""
    source = np.asarray(mask)
    if source.ndim != 2 or not np.issubdtype(source.dtype, np.integer):
        raise ValueError("Source mask must be a 2-D integer class-ID array")
    if source.size == 0 or source.min() < 0 or source.max() > 255:
        raise ValueError("Source mask IDs must be nonempty and within 0..255")
    lut = np.full(256, -1, dtype=np.int64)
    for raw_id, target in {0: IGNORE_INDEX, 255: IGNORE_INDEX, **CLASS_MAPPING}.items():
        lut[raw_id] = target
    mapped = lut[source]
    if np.any(mapped < 0):
        raise ValueError(f"Unexpected source IDs: {np.unique(source[mapped < 0]).tolist()}")
    return mapped


def target_counts(mask):
    values = np.asarray(mask)
    if values.ndim != 2 or not np.isin(values, TARGET_IDS).all():
        raise ValueError("Target mask must contain only 0, 1, 2, or 255")
    counts = np.bincount(values.ravel().astype(np.int64), minlength=256)
    return [int(counts[index]) for index in TARGET_IDS]
