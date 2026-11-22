"""Predict one original Potsdam image using the training crop normalization."""
import json

import numpy as np
import torch
from PIL import Image

from data_pipeline.dataset import normalize_rgb
from data_pipeline.labels import CLASS_COLORS, CLASS_NAMES, remap_mask
from data_pipeline.splits import ownership_mask
from data_pipeline.visualize import colorize_mask
from segmentation.evaluation import confusion, metrics, predict


def stitch(rgb, predict_tile):
    """Assemble native-resolution predictions, padding only incomplete edge tiles."""
    height, width, channels = rgb.shape
    if channels != 3 or min(height, width) == 0:
        raise ValueError("Expected a nonempty RGB image")
    output = torch.empty((height, width), dtype=torch.uint8)
    for y in range(0, height, 128):
        for x in range(0, width, 128):
            tile = rgb[y:y + 128, x:x + 128]
            h, w = tile.shape[:2]
            if h != 128 or w != 128:
                tile = np.pad(tile, ((0, 128-h), (0, 128-w), (0, 0)), mode="edge")
            prediction = predict_tile(normalize_rgb(tile)[None])[0]
            output[y:y+h, x:x+w] = prediction[:h, :w]
    return output


def official_report(path, info):
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    if (report.get("complete") is not True or report.get("device") != "cuda"
            or report.get("crops") != 8836 or report.get("pairs") != 576
            or any(report.get(k) != info[k] for k in ("checkpoint_sha256", "manifest_sha256_lf"))):
        raise ValueError(f"Incompatible or incomplete official Test report: {path}")
    return report


def image_figure(model, root, record):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    with Image.open(root / record["image"]) as image:
        rgb = np.array(image)
    with Image.open(root / record["mask"]) as image:
        target = remap_mask(np.array(image))
    target[~ownership_mask(record)] = 255
    pred = stitch(rgb, lambda tile: predict(model, tile))
    scores = metrics(confusion(torch.from_numpy(target), pred))
    colors = np.array(CLASS_COLORS, dtype=np.uint8)[pred.numpy()]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.5))
    for ax, title, layer in zip(axes, ("Original RGB", "Ground truth", "Prediction", "Prediction overlay"),
                                (rgb, colorize_mask(target), colors, rgb)):
        ax.imshow(layer, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    axes[-1].imshow(colors, alpha=.45, interpolation="nearest")
    fig.legend(handles=[Patch(color=np.array(c)/255, label=n) for n,c in zip(CLASS_NAMES,CLASS_COLORS)],
               loc="lower center", ncol=3)
    score = scores["miou"]
    label = f"{score:.2%}" if score is not None else "undefined"
    fig.suptitle(f"Scene {record['scene']}  |  {record['image'].split('/')[-1]}  |  image mIoU {label}")
    fig.tight_layout(rect=(0,.07,1,.92))
    return fig, scores
