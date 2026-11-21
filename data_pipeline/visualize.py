"""Only three semantic colors; ignored GT is transparent rather than a class."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .labels import CLASS_COLORS, IGNORE_INDEX, TARGET_IDS


def colorize_mask(mask):
    values = np.asarray(mask)
    if values.ndim != 2 or not np.isin(values, TARGET_IDS).all():
        raise ValueError("Visualization expects IDs 0, 1, 2 or 255")
    rgba = np.zeros((*values.shape, 4), dtype=np.uint8)
    for label, color in enumerate(CLASS_COLORS):
        rgba[values == label, :3] = color
        rgba[values == label, 3] = 255
    return rgba


def save_example(dataset, destination, index=0):
    path = Path(destination).resolve()
    if path == dataset.root or dataset.root in path.parents:
        raise ValueError("Visualization outputs must remain outside original data")
    rgb, target, metadata = dataset.raw_sample(index)
    labels = colorize_mask(target)
    overlay_labels = labels.copy()
    overlay_labels[:, :, 3] = np.where(target == IGNORE_INDEX, 0, 120)
    image = Image.fromarray(rgb).convert("RGBA")
    gt = Image.fromarray(labels)
    overlay = Image.alpha_composite(image, Image.fromarray(overlay_labels))
    width, height = image.size
    canvas = Image.new("RGBA", (width * 3, height + 22), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, width * 3, 21), fill=(24, 32, 45, 255))
    for position, (label, panel) in enumerate(zip(("RGB", "GT (ignore=alpha)", "Overlay"), (image, gt, overlay))):
        canvas.paste(panel, (position * width, 22))
        draw.text((position * width + 3, 4), label, fill=(255, 255, 255, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return metadata
