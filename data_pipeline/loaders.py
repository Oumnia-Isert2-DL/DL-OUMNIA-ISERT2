"""CPU/Windows defaults with reproducible crop selection and sampler order."""

import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import PotsdamDataset, read_manifest
from .splits import PARTITIONS


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def build_dataloaders(dataset_root, manifest_path, *, batch_size=1, num_workers=0,
                      seed=42, samples_per_image=1, augment=True, partitions=PARTITIONS):
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers nonnegative")
    manifest = read_manifest(manifest_path)
    if not partitions or set(partitions) - set(PARTITIONS):
        raise ValueError("Unknown or empty partition selection")
    loaders = {}
    for index, partition in enumerate(PARTITIONS):
        if partition not in partitions:
            continue
        dataset = PotsdamDataset(dataset_root, manifest, partition, seed=seed,
                                 samples_per_image=samples_per_image, augment=augment)
        generator = torch.Generator().manual_seed(seed + index)
        loaders[partition] = DataLoader(dataset, batch_size=batch_size, shuffle=partition == "train",
                                        num_workers=num_workers, generator=generator,
                                        worker_init_fn=seed_worker, pin_memory=False,
                                        persistent_workers=False, drop_last=False)
    return loaders


def set_train_epoch(loaders, epoch):
    """Call before iterating train each epoch, also when using spawned workers."""
    loader = loaders["train"]
    loader.dataset.set_epoch(epoch)
    loader.generator.manual_seed(loader.dataset.seed + int(epoch))
