"""CPU and CUDA training entry point with epoch-boundary resume."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchvision
from filelock import FileLock

from data_pipeline import build_dataloaders, set_train_epoch
from segmentation.engine import train_epoch, validate
from segmentation.model import WEIGHTS, VGGUNet

DEFAULT = Path("configs/training.json")
FIELDS = (
    "epoch",
    "train_loss",
    "val_loss",
    "buildings_iou",
    "vegetation_iou",
    "paved_iou",
    "val_miou",
    "epoch_seconds",
)


def configure(config):
    for key in ("threads", "batch_size", "epochs", "validate_every"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["device"] not in ("cpu", "cuda") or config["num_workers"] < 0:
        raise ValueError("Choose CPU or CUDA and a nonnegative worker count")
    if config["device"] == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable. Select a GPU runtime.")
    if not (
        math.isfinite(config["learning_rate"])
        and config["learning_rate"] > 0
        and math.isfinite(config["weight_decay"])
        and config["weight_decay"] >= 0
    ):
        raise ValueError("Invalid optimizer settings")
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])


def make_optimizer(model, config):
    return torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
        foreach=False,
    )


def provenance(config):
    manifest = Path(config["manifest"]).read_text(encoding="utf-8")
    return {
        "schema": 1,
        "model": "VGG16BN-UNet-v1",
        "initial_weights": WEIGHTS.name,
        "manifest_sha256_lf": hashlib.sha256(manifest.encode()).hexdigest(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
    }


def publish_history(run, history):
    temp = run / "history.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(history)
    os.replace(temp, run / "history.csv")


def verified_copy(source, destination):
    """Flush a sibling temporary file and compare it to the source before promotion."""
    temp = destination.with_suffix(destination.suffix + ".tmp")
    with source.open("rb") as src, temp.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
        dst.flush()
        os.fsync(dst.fileno())
    with source.open("rb") as src, temp.open("rb") as dst:
        if hashlib.file_digest(src, "sha256").digest() != hashlib.file_digest(dst, "sha256").digest():
            raise OSError(f"Checkpoint transfer failed verification: {destination}")
    os.replace(temp, destination)


def publish_outputs(run, state):
    # latest is authoritative. Replay on resume after an interrupted export.
    if state["best_epoch"] == state["epoch"]:
        temp = run / "best.pt.tmp"
        if state["config"].get("verify_checkpoint_copy"):
            verified_copy(run / "latest.pt", run / "best.pt")
        else:
            shutil.copyfile(run / "latest.pt", temp)
            os.replace(temp, run / "best.pt")
    elif state["best_epoch"] and not (run / "best.pt").is_file():
        raise FileNotFoundError("Best checkpoint is missing from this run")
    publish_history(run, state["history"])


def save_epoch(run, model, optimizer, config, info, history, best_epoch):
    numpy_kind, numpy_keys, position, has_gauss, cached = np.random.get_state()
    state = dict(
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        config=config,
        provenance=info,
        epoch=history[-1]["epoch"],
        history=history,
        best_epoch=best_epoch,
        torch_rng=torch.get_rng_state(),
        python_rng=random.getstate(),
        numpy_rng=(numpy_kind, numpy_keys.tolist(), position, has_gauss, cached),
    )
    if config.get("device") == "cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state()
    if config.get("verify_checkpoint_copy"):
        with tempfile.TemporaryDirectory() as scratch:
            local = Path(scratch) / "latest.pt"
            torch.save(state, local)
            verified_copy(local, run / "latest.pt")
    else:
        temp = run / "latest.pt.tmp"
        torch.save(state, temp)
        os.replace(temp, run / "latest.pt")
    publish_outputs(run, state)


def restore(run, model, optimizer, config, info):
    state = torch.load(run / "latest.pt", weights_only=True, map_location="cpu")
    if state["config"] != config or state["provenance"] != info:
        raise ValueError("Checkpoint configuration or provenance differs")
    history = state["history"]
    if [r["epoch"] for r in history] != list(range(1, state["epoch"] + 1)):
        raise ValueError("Incomplete checkpoint history")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    if config.get("device") == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    publish_outputs(run, state)
    return history, state["best_epoch"]


def fit(config, run, resume):
    configure(config)
    info = provenance(config)
    if resume and not (run / "latest.pt").is_file():
        raise FileNotFoundError("Resume requires latest.pt from a completed epoch")
    model = VGGUNet(
        weights=None if resume else WEIGHTS, trainable_stages=config["trainable_stages"]
    ).to(config["device"])
    optimizer = make_optimizer(model, config)
    history, best = [], 0
    if not resume:
        run.mkdir(parents=True, exist_ok=False)
    with FileLock(run / ".training.lock", timeout=0):
        if resume:
            history, best = restore(run, model, optimizer, config, info)
        elif config.get("verify_checkpoint_copy"):
            with (run / "config.json").open("x", encoding="utf-8") as stream:
                json.dump(config, stream, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
        loaders = build_dataloaders(
            config["dataset_root"],
            config["manifest"],
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            seed=config["seed"],
            partitions=("train", "val"),
        )
        for epoch in range(len(history) + 1, config["epochs"] + 1):
            start = perf_counter()
            set_train_epoch(loaders, epoch - 1)
            row = dict(
                epoch=epoch, train_loss=train_epoch(model, optimizer, loaders["train"])
            )
            if epoch % config["validate_every"] == 0 or epoch == config["epochs"]:
                row.update(validate(model, loaders["val"]))
                if not best or row["val_miou"] > history[best - 1]["val_miou"]:
                    best = epoch
            row["epoch_seconds"] = perf_counter() - start
            history.append(row)
            save_epoch(run, model, optimizer, config, info, history, best)
            print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    dataset = Path(config["dataset_root"]).resolve()
    if args.run.resolve().is_relative_to(dataset):
        parser.error("Choose a run directory outside the dataset")
    fit(config, args.run, args.resume)


if __name__ == "__main__":
    main()
