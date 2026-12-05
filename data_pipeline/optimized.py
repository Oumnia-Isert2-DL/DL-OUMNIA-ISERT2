"""Train-only RGB augmentation and a fixed unaugmented monitoring sample."""

import copy
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Subset

from data_pipeline import build_dataloaders


def photometric(rgb, rng):
    image = Image.fromarray(rgb)
    for operation, amount in (
        (ImageEnhance.Brightness, 0.15),
        (ImageEnhance.Contrast, 0.15),
        (ImageEnhance.Color, 0.10),
    ):
        image = operation(image).enhance(rng.uniform(1 - amount, 1 + amount))
    if rng.random() < 0.10:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))
    result = np.asarray(image)
    if rng.random() < 0.10:
        sigma = rng.uniform(0.005, 0.02)
        noise = np.random.default_rng(rng.getrandbits(64)).normal(
            0, 255 * sigma, result.shape
        )
        result = np.rint(np.clip(result + noise, 0, 255)).astype(np.uint8)
    return result


def loaders(config):
    data = build_dataloaders(
        config["dataset_root"],
        config["manifest"],
        partitions=("train", "val"),
        seed=config["seed"],
        batch_size=config["microbatch_size"],
        num_workers=config["num_workers"],
    )
    train = data["train"]
    dataset = train.dataset
    monitor = copy.copy(dataset)
    monitor.augment = False
    indices = random.Random(config["seed"]).sample(
        range(len(monitor)), min(config["monitor_crops"], len(monitor))
    )
    data["monitor"] = DataLoader(
        Subset(monitor, indices), batch_size=config["microbatch_size"]
    )
    dataset.rgb_transform = photometric
    # Keep every optimizer step at 32 images. The seeded shuffle changes the tail each epoch.
    data["train"] = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        drop_last=True,
        num_workers=train.num_workers,
        generator=train.generator,
        worker_init_fn=train.worker_init_fn,
    )
    return data
