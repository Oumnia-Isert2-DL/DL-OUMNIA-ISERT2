"""Bounded CUDA calibration on Train and Validation using the existing trainer."""

import gc
import math
from itertools import islice
from time import perf_counter

import torch

from data_pipeline import build_dataloaders, set_train_epoch
from scripts.train import configure, make_optimizer
from segmentation.engine import train_step, validate
from segmentation.model import VGGUNet
from segmentation.reproducibility import determinism_mode


def trial(config, batch):
    configure(config)
    loaders = build_dataloaders(
        config["dataset_root"],
        config["manifest"],
        seed=config["seed"],
        batch_size=batch,
        num_workers=0,
        partitions=("train", "val"),
    )
    if min(map(len, loaders.values())) <= 4:
        raise ValueError("Benchmark requires more than four batches per split")
    set_train_epoch(loaders, 0)
    torch.cuda.reset_peak_memory_stats()
    model = VGGUNet().cuda()
    optimizer = make_optimizer(model, config)
    model.train()
    train = iter(loaders["train"])
    train_step(model, optimizer, *next(train))
    torch.cuda.synchronize()
    start = perf_counter()
    for images, masks in islice(train, 3):
        train_step(model, optimizer, images, masks)
    torch.cuda.synchronize()
    train_seconds = (perf_counter() - start) / 3
    val = iter(loaders["val"])
    validate(model, islice(val, 1))
    torch.cuda.synchronize()
    start = perf_counter()
    validate(model, islice(val, 3))
    torch.cuda.synchronize()
    val_seconds = (perf_counter() - start) / 3
    return dict(
        batch_size=batch,
        determinism=determinism_mode(config),
        gpu=torch.cuda.get_device_name(),
        train_batch_s=train_seconds,
        val_batch_s=val_seconds,
        train_epoch_s=train_seconds * len(loaders["train"]),
        full_val_s=val_seconds * len(loaders["val"]),
        allocated=torch.cuda.memory_allocated(),
        reserved=torch.cuda.memory_reserved(),
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )


def calibrate(config):
    if config["device"] != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA runtime before benchmarking")
    results = []
    for batch in (1, 2, 4):
        gc.collect()
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info()
        if results and free < 2 * results[-1]["peak_reserved"] + 512 * 1024**2:
            print(f"Stopping before batch {batch}: insufficient measured headroom.")
            break
        try:
            row = trial(config, batch)
        except torch.cuda.OutOfMemoryError:
            print(f"CUDA ran out of memory at batch {batch}.")
            if not results:
                raise RuntimeError(
                    "Batch size 1 failed; restart with more free GPU memory."
                ) from None
            break
        results.append(row)
        print(row)
    gc.collect()
    torch.cuda.empty_cache()
    return results


def recommendation(rows):
    # Prefer the smallest batch within 10% of the fastest measured epoch.
    fastest = min(row["train_epoch_s"] for row in rows)
    choice = min(
        (r for r in rows if r["train_epoch_s"] <= 1.1 * fastest),
        key=lambda r: r["batch_size"],
    )
    # Budget at most about one validation second per three training seconds.
    frequency = max(1, math.ceil(3 * choice["full_val_s"] / choice["train_epoch_s"]))
    return choice, frequency
