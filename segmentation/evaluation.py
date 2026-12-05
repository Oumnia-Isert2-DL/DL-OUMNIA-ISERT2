"""Inference and valid-pixel statistics shared by the CLI and notebook."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from data_pipeline.labels import (
    CLASS_COLORS,
    CLASS_NAMES,
    IGNORE_INDEX,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from data_pipeline.visualize import colorize_mask
from segmentation.model import VGGUNet

CHECKPOINT = Path("checkpoints/vgg16bn-baseline/best.pt")
MANIFEST = Path("configs/data/splits.json")
DATA = Path("dataset/Potsdam_Dataset/potsdamRGB")
OUTPUT = Path("results/vgg16bn-baseline/test")


V1_SHA256 = "3f09cd3be07e7eaee3381b7985dc6ed23c3454a1a6dc58947aa731e2e71c8279"


RELEASE_RUNS = {"v1": "vgg16bn-baseline", "v2": "vgg16bn-finetune-v2", "v2.1": "vgg16bn-finetune-v21"}


def load_best(checkpoint=CHECKPOINT, manifest=MANIFEST, device="cpu", *, release="v1"):
    with checkpoint.open("rb") as stream:
        if stream.readline(100).startswith(b"version https://git-lfs.github.com/spec/"):
            raise ValueError("Checkpoint is a Git LFS pointer. Retrieve the materialized best.pt.")
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    provenance = state["provenance"]
    epoch = state["epoch"]
    if release == "v1":
        if (epoch, state["best_epoch"], provenance["model"], digest) != (15, 15, "VGG16BN-UNet-v1", V1_SHA256):
            raise ValueError("Expected the verified epoch-15 best VGG16BN-UNet checkpoint")
    elif release in ("v2", "v2.1"):
        if (epoch != state["best_epoch"] or epoch < 0 or provenance["model"] != "VGG16BN-UNet-v1"
                or provenance.get("experiment") != RELEASE_RUNS[release]
                or provenance.get("parent_checkpoint_sha256") != V1_SHA256):
            raise ValueError(f"Expected a validation-selected {release} checkpoint initialized from v1")
    else:
        raise ValueError("Select release v1, v2 or v2.1")
    manifest_hash = hashlib.sha256(manifest.read_text(encoding="utf-8").encode()).hexdigest()
    if manifest_hash != provenance["manifest_sha256_lf"]:
        raise ValueError("Split manifest differs from the training checkpoint")
    model = VGGUNet(weights=None)
    if model.parameter_counts()["total"] != 18555395:
        raise ValueError("Unexpected architecture")
    model.load_state_dict(state["model"], strict=True)
    model.requires_grad_(False).eval().to(device, memory_format=torch.channels_last)
    return model, dict(checkpoint_sha256=digest, epoch=epoch, release=release, manifest_sha256_lf=manifest_hash,
                       validation_miou=state["history"][-1]["val_miou"], device=device,
                       torch_version=str(torch.__version__))


@torch.inference_mode()
def forward_logits(model, images):
    device = next(model.parameters()).device
    logits = model(images.to(device, memory_format=torch.channels_last))
    if logits.shape != (len(images), 3, 128, 128) or not torch.isfinite(logits).all():
        raise ValueError("Unexpected logits or nonfinite model output")
    return logits


@torch.inference_mode()
def predict(model, images):
    return forward_logits(model, images).argmax(1).cpu()


def confusion(target, prediction):
    valid = target != IGNORE_INDEX
    pairs = 3 * target[valid] + prediction[valid]
    return torch.bincount(pairs, minlength=9).reshape(3, 3)


def metrics(matrix):
    rows, columns = matrix.sum(1), matrix.sum(0)
    intersection = matrix.diag()
    ious = [int(i) / int(u) if u else None for i, u in zip(intersection, rows + columns - intersection)]
    present = [score for score in ious if score is not None]
    total = int(rows.sum())
    return dict(iou=dict(zip(CLASS_NAMES, ious)), miou=sum(present) / len(present) if present else None,
                pixel_accuracy=int(intersection.sum()) / total if total else None, valid_pixels=total)


def rgb_pixels(image):
    hwc = image.cpu().permute(1, 2, 0).numpy()
    return np.rint(np.clip(hwc * IMAGENET_STD + IMAGENET_MEAN, 0, 1) * 255).astype(np.uint8)


def panels(image, target, prediction):
    rgb = Image.fromarray(rgb_pixels(image)).convert("RGBA")
    gt = Image.fromarray(colorize_mask(target.numpy()))
    pred = Image.fromarray(np.array(CLASS_COLORS, dtype=np.uint8)[prediction.numpy()]).convert("RGBA")
    canvas = Image.new("RGBA", (512, 152))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 511, 23), fill="#20252a")
    for i, (name, panel) in enumerate(zip(("RGB", "Ground truth", "Prediction", "Overlay"),
                                           (rgb, gt, pred, Image.blend(rgb, pred, 0.45)))):
        draw.text((i * 128 + 5, 4), name, fill="white")
        canvas.paste(panel, (i * 128, 24))
    return canvas


def patch_location(dataset, index):
    record_idx, xy = dataset.coordinates[index]
    record = dataset.records[record_idx]
    return dict(index=index, scene=record["scene"], image=record["image"], xy=list(xy))
