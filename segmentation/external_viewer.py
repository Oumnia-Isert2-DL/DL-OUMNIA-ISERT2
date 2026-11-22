"""Qualitative inference and export for unlabelled aerial images."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data_pipeline.labels import CLASS_COLORS, CLASS_NAMES
from segmentation.evaluation import predict
from segmentation.image_viewer import stitch

INPUT = Path("inference_inputs")
OUTPUT = Path("results/external_inference")


def external_images(folder=INPUT):
    if not folder.is_dir():
        return []
    return sorted((p for p in folder.iterdir() if p.is_file() and
                   p.suffix.lower() in {".png", ".jpg", ".jpeg"}), key=lambda p: p.name.casefold())


@torch.inference_mode()
def external_panels(model, path):
    with Image.open(path) as source:
        rgb = source.convert("RGB")
    ids = stitch(np.asarray(rgb), lambda tile: predict(model, tile))
    mask = Image.fromarray(np.asarray(CLASS_COLORS, dtype=np.uint8)[ids.numpy()])
    return rgb, mask, Image.blend(rgb, mask, 0.45)


def external_figure(path, layers):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, label, layer in zip(axes, ("Original RGB", "Prediction", "Prediction overlay"), layers):
        ax.imshow(layer, interpolation="nearest")
        ax.set_title(label)
        ax.axis("off")
    fig.legend(handles=[Patch(color=np.array(c)/255, label=n) for c, n in zip(CLASS_COLORS, CLASS_NAMES)],
               loc="lower center", ncol=3)
    fig.suptitle(f"Qualitative external-image inference | {path.name}")
    fig.tight_layout(rect=(0, .07, 1, .92))
    return fig


def save_external(path, layers, folder=OUTPUT):
    folder.mkdir(parents=True, exist_ok=True)
    rgb, mask, overlay = layers
    pair = Image.new("RGB", (2 * rgb.width, rgb.height))
    pair.paste(rgb, (0, 0))
    pair.paste(mask, (rgb.width, 0))
    paths = []
    for suffix, image in (("prediction", mask), ("overlay", overlay), ("rgb_and_prediction", pair)):
        dest = folder / f"{path.name}_{suffix}.png"
        image.save(dest)
        paths.append(dest)
    return paths
