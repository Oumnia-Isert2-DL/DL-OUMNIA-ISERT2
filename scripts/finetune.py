"""Full-network v2 fine-tuning with the existing Potsdam loaders and checkpoint publisher."""

import argparse
import gc
import json
import math
import tempfile
from pathlib import Path
from time import perf_counter

import torch
from filelock import FileLock

from data_pipeline import build_dataloaders, set_train_epoch
from scripts.train import configure, provenance, restore, save_epoch, verified_copy
from segmentation.engine import CRITERION, validate
from segmentation.evaluation import V1_SHA256, load_best
from segmentation.model import VGGUNet

DEFAULT = Path("configs/finetune_v2.json")
EXPERIMENT = "vgg16bn-finetune-v2"


def prepare(config, *, resume=False):
    configure(config)
    if (
        config["experiment"] != EXPERIMENT
        or config["trainable_stages"] != [1, 2, 3, 4, 5]
        or config["validate_every"] != 1
        or config["scheduler"] != "ReduceLROnPlateau"
    ):
        raise ValueError(
            "Expected full-network v2 with a Validation-driven plateau scheduler"
        )
    if (
        not 0 < config["encoder_learning_rate"] < math.inf
        or config["early_stopping_patience"] < 1
        or config["clip_grad_norm"] is not None
        and not 0 < config["clip_grad_norm"] < math.inf
    ):
        raise ValueError(
            "Invalid encoder rate, clipping norm or early stopping patience"
        )
    model = VGGUNet(
        weights=None, trainable_stages=config["trainable_stages"], train_encoder_bn=True
    )
    if not resume:
        baseline, _ = load_best(
            Path(config["initial_checkpoint"]), Path(config["manifest"])
        )
        model.load_state_dict(baseline.state_dict(), strict=True)
    counts = parameter_report(model)
    if counts["total"] != 18555395 or counts["frozen"] != 0:
        raise RuntimeError(f"Unexpected v2 model: {counts}")
    return model.to(config["device"]).train()


def parameter_report(model):
    encoder = {
        name: p.numel()
        for name, p in model.encoder.named_parameters()
        if p.requires_grad
    }
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return dict(
        total=total,
        trainable=trainable,
        trainable_encoder=sum(encoder.values()),
        trainable_decoder_head=trainable - sum(encoder.values()),
        frozen=total - trainable,
        encoder_layers=["encoder." + name for name in encoder],
    )


class Optimization:
    """Persist all v2 optimization and selection state in the existing optimizer checkpoint slot."""

    def __init__(self, model, config):
        self.optimizer = torch.optim.AdamW(
            [
                {
                    "params": model.encoder.parameters(),
                    "lr": config["encoder_learning_rate"],
                    "name": "encoder",
                },
                {
                    "params": [*model.decoder.parameters(), *model.head.parameters()],
                    "lr": config["learning_rate"],
                    "name": "decoder_head",
                },
            ],
            weight_decay=config["weight_decay"],
            foreach=False,
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="max",
            factor=config["scheduler_factor"],
            patience=config["scheduler_patience"],
            threshold=0,
            threshold_mode="abs",
        )
        self.amp = config["amp"] and config["device"] == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.clip = config["clip_grad_norm"]
        self.best_score = -math.inf
        self.stale = 0
        self.lr_history = []

    def state_dict(self):
        return dict(
            adamw=self.optimizer.state_dict(),
            scheduler=self.scheduler.state_dict(),
            scaler=self.scaler.state_dict(),
            best_score=self.best_score,
            stale=self.stale,
            lr_history=self.lr_history,
        )

    def load_state_dict(self, state):
        self.optimizer.load_state_dict(state["adamw"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.best_score, self.stale, self.lr_history = (
            state["best_score"],
            state["stale"],
            state["lr_history"],
        )

    def observe(self, score):
        if not math.isfinite(score):
            raise ValueError("Nonfinite validation mIoU")
        self.scheduler.step(score)
        if score > self.best_score:
            self.best_score, self.stale = score, 0
            return True
        self.stale += 1
        return False

    def step(self, model, images, masks):
        device = next(model.parameters()).device
        images, masks = images.to(device), masks.to(device)
        count = int((masks != CRITERION.ignore_index).sum())
        if not count:
            return 0.0, 0
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=self.amp):
            logits = model(images)
            loss = CRITERION(logits, masks)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite fine-tuning loss")
        self.scaler.scale(loss).backward()
        if self.clip is not None:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return loss.item() * count, count


def loaders(config, *partitions):
    return build_dataloaders(
        config["dataset_root"],
        config["manifest"],
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        seed=config["seed"],
        partitions=partitions,
    )


def trial(config):
    model = prepare(config)
    state = Optimization(model, config)
    loader = loaders(config, "train")["train"]
    batches = iter(loader)
    warmup = next(batches)
    batch = next(batches)
    free, _ = torch.cuda.mem_get_info()
    budget = free + torch.cuda.memory_reserved()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    state.step(model, *warmup)
    torch.cuda.synchronize()
    start = perf_counter()
    _, count = state.step(model, *batch)
    torch.cuda.synchronize()
    if not count:
        raise ValueError("No supervised benchmark pixels")
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_reserved()
    return dict(
        batch_size=len(batch[0]),
        images_per_second=len(batch[0]) / elapsed,
        seconds=elapsed,
        peak_reserved=peak,
        peak_allocated=torch.cuda.max_memory_allocated(),
        available_budget=budget,
        safe=peak <= budget * config["benchmark_memory_fraction"],
    )


def benchmark(config):
    # Notebook runs this entire command in a disposable Python process.
    if config["device"] != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Select a Colab GPU runtime")
    rows = []
    for size in sorted(set(config["benchmark_batches"])):
        if size < 1:
            raise ValueError("Benchmark batch sizes must be positive")
        gc.collect()
        torch.cuda.empty_cache()
        try:
            row = trial(dict(config, batch_size=size))
        except torch.cuda.OutOfMemoryError:
            rows.append(dict(batch_size=size, safe=False, oom=True))
            break
        rows.append(row)
        print(row, flush=True)
        if not row["safe"]:
            break
    safe = [r for r in rows if r["safe"]]
    if not safe:
        raise RuntimeError(f"No safe GPU batch measured: {rows}")
    return dict(
        gpu=torch.cuda.get_device_name(),
        trials=rows,
        selected=max(safe, key=lambda r: r["images_per_second"])["batch_size"],
    )


def write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_fallback(run, model, config, info, baseline):
    # Epoch zero is a candidate for inference. Training RNG and optimizer start fresh.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "initial.pt"
        torch.save(
            dict(
                epoch=0,
                best_epoch=0,
                config=config,
                provenance=info,
                model=model.state_dict(),
                history=[dict(epoch=0, **baseline)],
            ),
            path,
        )
        verified_copy(path, run / "initial.pt")
        verified_copy(path, run / "best.pt")


def fit(config, run, resume=False):
    run = Path(run).resolve()
    if (
        not (run.name == EXPERIMENT or run.name.startswith(EXPERIMENT + "-"))
        or "vgg16bn-baseline" in run.parts
        or run.is_relative_to(Path("models/releases").resolve())
        or run.is_relative_to(Path(config["dataset_root"]).resolve())
    ):
        raise ValueError("Choose a dedicated vgg16bn-finetune-v2 run directory")
    info = dict(
        provenance(config),
        initial_weights="MVP v1 epoch 15",
        experiment=EXPERIMENT,
        parent_checkpoint_sha256=V1_SHA256,
    )
    if not resume:
        run.mkdir(parents=True, exist_ok=False)
    with FileLock(run / ".training.lock", timeout=0):
        latest = run / "latest.pt"
        model = prepare(config, resume=resume and latest.is_file())
        state = Optimization(model, config)
        data = loaders(config, "train", "val")
        history, best = [], 0
        if resume and latest.is_file():
            history, best = restore(run, model, state, config, info)
            if not (run / "best.pt").exists() and best == 0:
                verified_copy(run / "initial.pt", run / "best.pt")
        else:
            if resume and (
                json.loads((run / "metadata.json").read_bytes())["provenance"] != info
                or json.loads((run / "config.json").read_bytes()) != config
            ):
                raise ValueError(
                    "Interrupted initialization configuration or provenance differs"
                )
            write_json(run / "config.json", config)
            write_json(
                run / "metadata.json",
                dict(provenance=info, parameters=parameter_report(model)),
            )
            write_json(run / "benchmark.json", config.get("benchmark", {}))
            baseline = validate(model, data["val"])
            write_json(run / "initial_validation.json", baseline)
            state.best_score = baseline["val_miou"]
            save_fallback(run, model, config, info, baseline)
        for epoch in range(len(history) + 1, config["epochs"] + 1):
            if state.stale >= config["early_stopping_patience"]:
                break
            start = perf_counter()
            model.train()
            set_train_epoch(data, epoch - 1)
            weighted_loss = pixels = 0
            rates = {g["name"]: g["lr"] for g in state.optimizer.param_groups}
            for images, masks in data["train"]:
                loss, count = state.step(model, images, masks)
                weighted_loss += loss
                pixels += count
            if not pixels:
                raise ValueError("No supervised pixels in the epoch")
            row = dict(
                epoch=epoch,
                train_loss=weighted_loss / pixels,
                **validate(model, data["val"]),
                epoch_seconds=perf_counter() - start,
            )
            history.append(row)
            if state.observe(row["val_miou"]):
                best = epoch
            state.lr_history.append(dict(epoch=epoch, **rates))
            save_epoch(run, model, state, config, info, history, best)
            export_summary(run, state, best, epoch)
            print(json.dumps(row), flush=True)
        export_summary(run, state, best, len(history))


def export_summary(run, state, best, epoch):
    write_json(run / "learning_rates.json", state.lr_history)
    write_json(
        run / "validation_summary.json",
        dict(
            best_epoch=best,
            best_val_miou=state.best_score,
            completed_epochs=epoch,
            epochs_without_improvement=state.stale,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "benchmark", "start", "resume"))
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    if args.action in ("start", "resume") and args.run is None:
        parser.error("--run required")
    config = json.loads(
        (
            (args.run / "config.json") if args.action == "resume" else args.config
        ).read_bytes()
    )
    if args.action == "inspect":
        model = prepare(config)
        Optimization(model, config)
        result = dict(
            parameters=parameter_report(model),
            initial_validation=validate(model, loaders(config, "val")["val"]),
        )
    elif args.action == "benchmark":
        result = benchmark(config)
    else:
        fit(config, args.run, args.action == "resume")
        return
    print(json.dumps(result, indent=2))
    if args.result:
        write_json(args.result, result)


if __name__ == "__main__":
    main()
