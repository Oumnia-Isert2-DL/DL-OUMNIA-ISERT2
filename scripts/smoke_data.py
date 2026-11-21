"""Load a few real CPU batches and save three tiny examples; no model or training."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torchvision

from data_pipeline import build_dataloaders, set_train_epoch
from data_pipeline.visualize import save_example
from scripts.audit_dataset import validate_output_paths


def representative_index(dataset, max_candidates=32):
    """Bounded, deterministic GT preview selection; does not alter evaluation inputs."""
    if len(dataset) < 1 or max_candidates < 1:
        raise ValueError("Preview selection needs samples and a positive candidate limit")
    indices = np.linspace(0, len(dataset) - 1, min(max_candidates, len(dataset)), dtype=int)
    best_index, best_score = 0, -1
    for index in indices:
        _, target, _ = dataset.raw_sample(int(index))
        score = len(set(np.unique(target).tolist()) - {255})
        if score > best_score:
            best_index, best_score = int(index), score
        if score == 3:
            break
    return best_index


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset/Potsdam_Dataset/potsdamRGB"))
    parser.add_argument("--manifest", type=Path, default=Path("configs/data/splits.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/data_smoke.json"))
    parser.add_argument("--examples", type=Path, default=Path("docs/data_examples"))
    args = parser.parse_args(argv)
    destinations = validate_output_paths(args.dataset_root,
                                         [args.output] + [args.examples / (part + ".png") for part in ("train", "val", "test")])
    if args.manifest.resolve() in destinations:
        raise ValueError("Smoke outputs must not overwrite the manifest")
    torch.set_num_threads(2)
    loaders = build_dataloaders(args.dataset_root, args.manifest)
    set_train_epoch(loaders, 0)
    results = {"torch": torch.__version__, "torchvision": torchvision.__version__, "cuda_build": torch.version.cuda,
               "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(), "splits": {}}
    for partition, loader in loaders.items():
        images, masks = next(iter(loader))
        assert images.shape == (1, 3, 128, 128) and images.dtype == torch.float32
        assert masks.shape == (1, 128, 128) and masks.dtype == torch.int64
        assert torch.isfinite(images).all() and set(masks.unique().tolist()) <= {0, 1, 2, 255}
        if partition == "train":
            assert torch.any(masks != 255)
        example_index = representative_index(loader.dataset)
        metadata = save_example(loader.dataset, args.examples / (partition + ".png"), index=example_index)
        metadata["virtual_index"] = example_index
        results["splits"][partition] = {"virtual_samples": len(loader.dataset), "images_shape": list(images.shape),
                                        "masks_shape": list(masks.shape), "images_dtype": str(images.dtype),
                                        "masks_dtype": str(masks.dtype), "observed_target_ids": masks.unique().tolist(),
                                        "example": metadata}
    repeated = build_dataloaders(args.dataset_root, args.manifest)
    set_train_epoch(loaders, 0)
    set_train_epoch(repeated, 0)
    first, second = next(iter(loaders["train"])), next(iter(repeated["train"]))
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    results["same_seed_reproduces_first_training_batch"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
