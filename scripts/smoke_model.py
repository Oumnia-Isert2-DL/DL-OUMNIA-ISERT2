"""Inspect parameters or benchmark one real Train step and one Val forward on CPU."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import psutil


def memory():
    process = psutil.Process().memory_info()
    if sys.platform == "win32":
        peak = process.peak_wset
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
    return {
        "peak_process_mib": round(peak / 2**20, 1),
        "available_mib": round(psutil.virtual_memory().available / 2**20, 1),
    }


def check_memory(label, reserve):
    sample = memory()
    print(json.dumps({"phase": label, **sample}), flush=True)
    if sample["available_mib"] < reserve:
        raise SystemExit(f"Stopped before {label}: fewer than {reserve} MiB available.")
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", action="store_true")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use random weights only for this diagnostic",
    )
    args = parser.parse_args()
    check_memory("import", 350)
    import torch

    from data_pipeline import build_dataloaders, set_train_epoch
    from scripts.train import DEFAULT, configure, make_optimizer
    from segmentation.engine import train_step
    from segmentation.model import WEIGHTS, VGGUNet

    config = json.loads(Path(DEFAULT).read_bytes())
    configure(config)
    if args.parameters:
        with torch.device("meta"):
            print(json.dumps(VGGUNet(weights=None).parameter_counts()))
        return
    check_memory("construct_model", 384 if args.offline else 700)
    model = VGGUNet(weights=None if args.offline else WEIGHTS)
    optimizer = make_optimizer(model, config)
    loaders = build_dataloaders(
        config["dataset_root"], config["manifest"], seed=config["seed"]
    )
    set_train_epoch(loaders, 0)
    check_memory("validation_forward", 256)
    start = perf_counter()
    images, masks = next(iter(loaders["val"]))
    assert images.dtype == torch.float32 and masks.dtype == torch.int64
    model.eval()
    with torch.inference_mode():
        output = model(images)
        assert output.shape == (1, 3, 128, 128) and torch.isfinite(output).all()
    val_seconds = perf_counter() - start
    del output
    check_memory("training_step", 350)
    start = perf_counter()
    images, masks = next(iter(loaders["train"]))
    model.train()
    timings = {}
    loss, count = train_step(
        model,
        optimizer,
        images,
        masks,
        timings,
        before_backward=lambda: check_memory("backward", 192),
    )
    train_seconds = perf_counter() - start
    assert count and all(
        p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
    )
    print(
        json.dumps(
            {
                "weights": "random diagnostic" if args.offline else WEIGHTS.name,
                "counts": model.parameter_counts(),
                "train_loss": loss / count,
                **timings,
                "train_batch_seconds": train_seconds,
                "val_batch_seconds": val_seconds,
                "estimated_train_hours": train_seconds * len(loaders["train"]) / 3600,
                "estimated_full_val_hours": val_seconds * len(loaders["val"]) / 3600,
                **memory(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
