"""Validate on a few Validation crops, or run the frozen held-out evaluation once."""
import csv
import json
import platform
from itertools import islice
from time import perf_counter

import numpy as np
import torch

from data_pipeline import build_dataloaders
from data_pipeline.labels import CLASS_NAMES
from segmentation.evaluation import (
    DATA,
    MANIFEST,
    confusion,
    forward_logits,
    load_best,
    metrics,
    panels,
    patch_location,
    predict,
    rgb_pixels,
)


def smoke(model):
    loader = build_dataloaders(DATA, MANIFEST, partitions=("val",))["val"]
    start = perf_counter()
    for index, (images, target) in enumerate(islice(loader, 8)):
        prediction = predict(model, images)
        raw, _, _ = loader.dataset.raw_sample(index)
        assert images.shape == (1, 3, 128, 128) and prediction.shape == target.shape == (1, 128, 128)
        assert not prediction.requires_grad and np.array_equal(rgb_pixels(images[0]), raw)
    print(f"Validation smoke passed. Eight batches in {perf_counter() - start:.2f}s", flush=True)


def save_report(report, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


    scores = {**report["iou"], "mIoU": report["miou"], "pixel_accuracy": report["pixel_accuracy"]}
    with (out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("metric", "fraction"))
        writer.writerows(scores.items())
    with (out / "scenes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("scene", "crops", "valid_pixels", *CLASS_NAMES, "mIoU", "accuracy", "loss"))
        for scene, entry in {"all":report, **report["per_scene"]}.items():
            writer.writerow((scene, entry["crops"], entry["valid_pixels"], *entry["iou"].values(),
                             entry["miou"], entry["pixel_accuracy"], entry["test_loss"]))
    with (out / "confusion.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("scope", "ground_truth", "prediction", "valid_pixels"))
        for scope, entry in {"all": report, **report["per_scene"]}.items():
            for label, row in zip(CLASS_NAMES, entry["confusion_gt_rows_pred_cols"]):
                for predicted, count in zip(CLASS_NAMES, row):
                    writer.writerow((scope, label, predicted, count))
    matrix = np.asarray(report["confusion_gt_rows_pred_cols"])
    names = ["Buildings", "Vegetation", "Roads/paved"]
    fig, ax = plt.subplots(figsize=(6, 4.8), layout="constrained")
    pct = 100 * matrix / matrix.sum(axis=1, keepdims=True)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    ax.set(xticks=range(3), yticks=range(3), xticklabels=names, yticklabels=names,
           xlabel="Predicted class", ylabel="Ground truth", title="Held-out Test | valid pixels")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:,}\n{pct[i,j]:.1f}%", ha="center", va="center",
                color="white" if pct[i,j] > 55 else "black")
    fig.savefig(out / "confusion.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    axes[0].bar(names, matrix.sum(1) / matrix.sum() * 100)
    axes[0].set_ylabel("Share of labelled pixels (%)")
    axes[1].bar(names, 100 * (1 - matrix.diagonal() / matrix.sum(1)), color="tab:orange")
    axes[1].set_ylabel("Misclassified within GT class (%)")
    fig.savefig(out / "class_distribution_errors.png", dpi=160)
    plt.close(fig)
    lines = ["# Held-out Potsdam Test", "", f"Epoch {report['epoch']} was selected on Validation before Test evaluation.",
             f"Four scenes, 576 pairs, {report['crops']:,} crops and {report['valid_pixels']:,} owned, labelled pixels.",
             "IoUs use the global confusion matrix. GT 255 excludes cars, clutter and unowned overlap.", ""]
    lines.extend(f"- {name}: {value:.2%}" for name, value in scores.items())
    lines.append(f"- Valid-pixel cross entropy: {report['test_loss']:.5f}")
    lines += ["", "Each scene contributes its lowest and highest crop mIoU among crops with at least 50% valid pixels.",
              "These illustrate the range of performance. See metrics.json for coordinates and class-specific crop scores.",
              "The spatial buffer separates scene IDs. Metric geographic independence has not been established."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


@torch.inference_mode()
def evaluate(model, info, output):
    if next(model.parameters()).device.type != "cuda" or model.training:
        raise RuntimeError("Final Test requires the frozen model in eval mode on CUDA")
    loader = build_dataloaders(DATA, MANIFEST, partitions=("test",))["test"]
    ds = loader.dataset
    scenes = sorted({r["scene"] for r in ds.records})
    if (len(scenes), len(ds.records), len(ds)) != (4, 576, 8836):
        raise ValueError("Unexpected Test inventory")
    output.mkdir(parents=True, exist_ok=False)
    total = torch.zeros(3, 3, dtype=torch.long)
    examples, images_to_save = {}, {}
    scene_counts = {s: torch.zeros_like(total) for s in scenes}
    loss_sums = dict.fromkeys(scenes, 0.0)
    crop_counts = dict.fromkeys(scenes, 0)
    start = perf_counter()
    for index, (images, targets) in enumerate(loader):
        logits = forward_logits(model, images)
        loss = torch.nn.functional.cross_entropy(logits, targets.to(logits.device), ignore_index=255, reduction="sum")
        pred = logits.argmax(1).cpu()[0]
        cm = confusion(targets[0], pred)
        total += cm
        location = patch_location(ds, index)
        scene = location["scene"]
        scene_counts[scene] += cm
        loss_sums[scene] += loss.item()
        crop_counts[scene] += 1
        if cm.sum() >= targets[0].numel() // 2:
            scores = metrics(cm)
            for label, sign in (("difficult", -1), ("successful", 1)):
                key = f"{location['scene']}_{label}"
                if key not in examples or sign * scores["miou"] > sign * examples[key]["miou"]:
                    examples[key] = dict(**location, **scores)
                    images_to_save[key] = panels(images[0], targets[0], pred)
        if (index + 1) % 200 == 0:
            print(f"{index + 1}/{len(ds)} crops | {perf_counter()-start:.0f}s", flush=True)
    expected = ds.manifest["summary"]["test"]["owned_target_counts"][:3]
    if total.sum(1).tolist() != expected or len(examples) != 8:
        raise RuntimeError("Coverage or example selection incomplete")
    report = dict(**info, python=platform.python_version(), threads=torch.get_num_threads(), batch_size=1,
                  crops=len(ds), pairs=len(ds.records), scenes=scenes, seconds=perf_counter()-start,
                  class_order=CLASS_NAMES, confusion_gt_rows_pred_cols=total.tolist(), **metrics(total), examples=examples)
    report.update(complete=True, gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                  test_loss=sum(loss_sums.values()) / report["valid_pixels"], per_scene={})
    for scene, matrix in scene_counts.items():
        report["per_scene"][scene] = dict(**metrics(matrix), crops=crop_counts[scene],
            confusion_gt_rows_pred_cols=matrix.tolist(), test_loss=loss_sums[scene] / int(matrix.sum()))
    for key, panel in images_to_save.items():
        panel.save(output / f"{key}.png")
    pending = output / "metrics.json.tmp"
    pending.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(output / "metrics.json")
    save_report(report, output)
    print(json.dumps(metrics(total)), flush=True)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from segmentation.evaluation import CHECKPOINT

    parser = argparse.ArgumentParser(description="Validation smoke for a selected checkpoint")
    parser.add_argument("--release", choices=("v1", "v2"), default="v1")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint or (CHECKPOINT if args.release == "v1" else Path("checkpoints/vgg16bn-finetune-v2/best.pt"))
    smoke(load_best(checkpoint, release=args.release)[0])
