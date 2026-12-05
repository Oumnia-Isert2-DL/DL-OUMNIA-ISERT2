"""One 40-epoch V2.1 run, initialized from the verified V1 release."""

import argparse
import gc
import json
import math
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import torch
from filelock import FileLock

from data_pipeline import set_train_epoch
from data_pipeline.optimized import loaders
from scripts.finetune import parameter_report, save_fallback, write_json
from scripts.train import (
    FIELDS,
    configure,
    provenance,
    restore,
    save_epoch,
    verified_copy,
)
from segmentation.evaluation import (
    V1_SHA256,
    confusion,
    load_best,
    metrics,
    patch_location,
)
from segmentation.optimized import Optimization, OptimizedVGGUNet, loss_sums

DEFAULT = Path("configs/finetune_v21.json")
EXPERIMENT = "vgg16bn-finetune-v21"


def check_config(cfg):
    # Only runtime and integration details may vary in this experiment.
    recipe = json.loads(DEFAULT.read_bytes())
    runtime = {
        "device",
        "threads",
        "num_workers",
        "dataset_root",
        "manifest",
        "microbatch_size",
    }
    for key in recipe.keys() - runtime:
        if cfg[key] != recipe[key]:
            raise ValueError(f"V2.1 recipe differs at {key}")
    if cfg["microbatch_size"] not in (1, 2, 4, 8, 16, 32):
        raise ValueError("Microbatch must divide the logical batch of 32")


def prepare(cfg, resume=False):
    check_config(cfg)
    configure(cfg)
    model = OptimizedVGGUNet(
        weights=None, trainable_stages=cfg["trainable_stages"], train_encoder_bn=True
    )
    if not resume:
        source, reference = load_best(
            Path(cfg["initial_checkpoint"]), Path(cfg["manifest"])
        )
        model.load_state_dict(source.state_dict(), strict=True)
        model.released_validation_miou = reference["validation_miou"]
    counts = parameter_report(model)
    if counts["total"] != 18555395 or counts["frozen"]:
        raise ValueError(f"Unexpected trainable model: {counts}")
    return model.to(cfg["device"]).train()


def probe(cfg):
    model = prepare(cfg)
    state = Optimization(model, cfg)
    rgb = torch.randn(32, 3, 128, 128)
    target = torch.randint(0, 3, (32, 128, 128))
    target[:, :8] = 255
    free, _ = torch.cuda.mem_get_info()
    budget = free + torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    # Account for Adam moments and live accumulated gradients in steady state.
    for _ in range(12):
        state.step(model, rgb, target)
        if state.optimizer.state:
            break
    else:
        raise FloatingPointError("AMP benchmark could not complete an optimizer update")
    state.step(model, rgb, target)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_reserved()
    return dict(
        peak_reserved=peak,
        budget=budget,
        safe=peak <= budget * cfg["benchmark_memory_fraction"],
    )


def benchmark(cfg):
    if cfg["device"] != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime for the memory check")
    attempts = []
    for size in (32, 16, 8, 4, 2, 1):
        gc.collect()
        torch.cuda.empty_cache()
        try:
            row = probe(dict(cfg, microbatch_size=size))
        except torch.cuda.OutOfMemoryError:
            row = dict(safe=False, oom=True)
        attempts.append(dict(microbatch_size=size, **row))
        if row["safe"]:
            return dict(
                gpu=torch.cuda.get_device_name(),
                selected=size,
                accumulation_steps=32 // size,
                attempts=attempts,
            )
    raise RuntimeError(f"No safe CUDA microbatch: {attempts}")


def losses(ce, dice, pixels):
    if not pixels or not math.isfinite(ce + dice):
        raise FloatingPointError("Missing supervision or nonfinite loss")
    return dict(ce=ce / pixels, dice=dice / pixels, loss=(ce + dice) / (2 * pixels))


@torch.inference_mode()
def measure(model, loader, *, scenes=False):
    model.eval()
    device = next(model.parameters()).device
    matrix = torch.zeros(3, 3, dtype=torch.long)
    per_scene = defaultdict(lambda: torch.zeros_like(matrix))
    ce = dice = 0.0
    offset = 0
    for rgb, target in loader:
        logits = model(rgb.to(device))
        a, b = loss_sums(logits, target.to(device))
        ce += a.item()
        dice += b.item()
        pred = logits.argmax(1).cpu()
        if scenes:
            for i in range(len(target)):
                name = patch_location(loader.dataset, offset + i)["scene"]
                per_scene[name] += confusion(target[i], pred[i])
            offset += len(target)
        else:
            matrix += confusion(target, pred)
    if scenes:
        if offset != len(loader.dataset):
            raise ValueError("Incomplete Validation coverage")
        matrix = sum(per_scene.values(), matrix)
    return dict(
        **metrics(matrix),
        **losses(ce, dice, int(matrix.sum())),
        per_scene={name: metrics(cm) for name, cm in per_scene.items()},
    )


def train_epoch(model, state, loader):
    model.train()
    ce = dice = 0.0
    pixels = 0
    for images, masks in loader:
        a, b, n = state.step(model, images, masks)
        ce += a
        dice += b
        pixels += n
    return losses(ce, dice, pixels)


def validation_fields(val):
    buildings, vegetation, paved = val["iou"].values()
    return dict(
        val_loss=val["loss"],
        val_miou=val["miou"],
        buildings_iou=buildings,
        vegetation_iou=vegetation,
        paved_iou=paved,
    )


def publish(run, records, initial):
    """Replay derived artifacts from the authoritative latest checkpoint on resume."""
    row = records[-1]
    epoch, best_ft, best = (
        row["epoch"],
        row["best_finetuned_epoch"],
        row["best_overall_epoch"],
    )
    if epoch == best_ft:
        verified_copy(run / "latest.pt", run / "best_finetuned.pt")
    elif not (run / "best_finetuned.pt").is_file():
        raise FileNotFoundError("Missing earlier best_finetuned.pt")
    if best == 0 and not (run / "best.pt").is_file():
        verified_copy(run / "initial.pt", run / "best.pt")
    selected = records[best - 1]["validation"] if best else initial
    summary = dict(
        completed_epochs=epoch,
        best_overall_epoch=best,
        best_finetuned_epoch=best_ft,
        best_finetuned_miou=records[best_ft - 1]["val_miou"],
        selected_miou=selected["miou"],
        initial_miou=initial["miou"],
        released_v1_miou=initial["released_v1_miou"],
        exceeded_initial=bool(best),
        selected_per_scene=selected["per_scene"],
    )
    write_json(run / "validation_summary.json", summary)
    write_json(run / "epoch_metrics.json", records)
    return summary


def plot(run, records, initial):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    xs = [r["epoch"] for r in records]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, key, label in zip(
        axes.flat,
        ("miou", "loss", "ce", "dice"),
        ("mIoU", "Combined loss", "Cross-entropy", "Soft Dice loss"),
    ):
        for part in (
            ("validation", "monitor")
            if key == "miou"
            else ("training", "validation", "monitor")
        ):
            ax.plot(xs, [r[part][key] for r in records], label=part)
        if key == "miou":
            ax.axhline(
                initial["released_v1_miou"],
                ls="--",
                label="Released V1 Validation",
                color="black",
            )
        ax.set(xlabel="Epoch", ylabel=label)
        ax.legend(fontsize=8)
    fig.savefig(run / "training.png")
    plt.close(fig)


def fit(cfg, run, resume=False, *, stop_file=None):
    check_config(cfg)
    run = Path(run).resolve()
    if (
        run.name != EXPERIMENT
        or run.is_relative_to(Path(cfg["dataset_root"]).resolve())
        or run.is_relative_to(Path("models/releases").resolve())
        or {"vgg16bn-finetune-v2", "vgg16bn-baseline"} & set(run.parts)
    ):
        raise ValueError("Choose a dedicated V2.1 experiment directory")
    info = dict(
        provenance(cfg),
        experiment=EXPERIMENT,
        initial_weights="MVP v1 epoch 15",
        parent_checkpoint_sha256=V1_SHA256,
    )
    run.mkdir(parents=True, exist_ok=resume)
    with FileLock(run / ".training.lock", timeout=0):
        saved_cfg = run / "config.json"
        if saved_cfg.exists() and json.loads(saved_cfg.read_bytes()) != cfg:
            raise ValueError("Resume configuration differs from original run")
        write_json(saved_cfg, cfg)
        continuing = resume and (run / "latest.pt").is_file()
        model = prepare(cfg, continuing)
        state = Optimization(model, cfg)
        data = loaders(cfg)
        if continuing:
            history, best = restore(run, model, state, cfg, info)
            initial = json.loads((run / "initial_validation.json").read_bytes())
            publish(run, state.records, initial)
        else:
            history, best = [], 0
            initial = measure(model, data["val"], scenes=True)
            initial["released_v1_miou"] = model.released_validation_miou
            write_json(run / "initial_validation.json", initial)
            write_json(
                run / "metadata.json",
                dict(provenance=info, parameters=parameter_report(model)),
            )
            save_fallback(run, model, cfg, info, validation_fields(initial))
        for epoch in range(len(history) + 1, cfg["epochs"] + 1):
            start = perf_counter()
            set_train_epoch(data, epoch - 1)
            rates = {g["name"]: g["lr"] for g in state.optimizer.param_groups}
            train = train_epoch(model, state, data["train"])
            val = measure(model, data["val"], scenes=True)
            monitor = measure(model, data["monitor"])
            previous_ft = (
                state.records[-1]["best_finetuned_epoch"] if state.records else 0
            )
            best_ft = (
                epoch
                if not previous_ft or val["miou"] > history[previous_ft - 1]["val_miou"]
                else previous_ft
            )
            if val["miou"] > (
                history[best - 1]["val_miou"]
                if best
                else max(initial["miou"], initial["released_v1_miou"])
            ):
                best = epoch
            row = dict(
                epoch=epoch,
                train_loss=train["loss"],
                **validation_fields(val),
                epoch_seconds=perf_counter() - start,
                training=train,
                validation=val,
                monitor=monitor,
                learning_rates=rates,
                monitor_minus_val_miou=monitor["miou"] - val["miou"],
                best_finetuned_epoch=best_ft,
                best_overall_epoch=best,
            )
            state.records.append(row)
            history.append({key: row[key] for key in FIELDS})
            state.scheduler.step()
            save_epoch(run, model, state, cfg, info, history, best)
            publish(run, state.records, initial)
            print(json.dumps(row), flush=True)
            if stop_file is not None and epoch < cfg["epochs"] and stop_file.is_file():
                print(f"Stopped after saving epoch {epoch}. Resume continues at epoch {epoch + 1}.", flush=True)
                return
        plot(run, state.records, initial)
        summary = json.loads((run / "validation_summary.json").read_bytes())
        print(
            "Fine-tuning exceeded V1."
            if summary["exceeded_initial"]
            else "Fine-tuning did not exceed V1. best.pt contains the original initialization.",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("benchmark", "start", "resume"))
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--stop-file", type=Path, help="Launch-specific stop request checked after each saved epoch")
    args = parser.parse_args()
    if args.action in ("start", "resume") and args.run is None:
        parser.error("--run required")
    config_file = args.run / "config.json" if args.action == "resume" else args.config
    cfg = json.loads(config_file.read_bytes())
    if args.action == "benchmark":
        result = benchmark(cfg)
        if args.result:
            write_json(args.result, result)
        print(json.dumps(result), flush=True)
    else:
        if cfg.get("benchmark", {}).get("selected") != cfg["microbatch_size"]:
            raise ValueError("Complete the memory check for this configuration first")
        fit(cfg, args.run, args.action == "resume", stop_file=args.stop_file)


if __name__ == "__main__":
    main()
