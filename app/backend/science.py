"""Read-only adapters over the published evidence; no dataset raster access."""

import csv
import json
import re
from functools import lru_cache

from pydantic import BaseModel

from app.backend.inference import ROOT
from segmentation.optimized import lr_fraction


def read(path):
    return json.loads((ROOT / path).read_bytes())


class Science(BaseModel):
    reports: dict[str, dict]
    partitions: dict[str, dict]
    contract: dict
    parameters: dict[str, int]
    release: dict
    epochs: int
    history: list[dict]
    v2: dict
    learning_rates: list[dict]
    baseline: dict
    v2_config: dict
    environment: dict
    recipe: dict
    demo: dict


@lru_cache
def science():
    experiment = "experiments/v2.1"
    source = f"{experiment}/colab-through-34"
    reports = {v: read(f"experiments/{v}/test/metrics.json") for v in ("v1", "v2.1")}
    record = read("models/releases/v2.1/release.json")
    if record["evaluated_checkpoint_sha256"] != reports["v2.1"]["checkpoint_sha256"]:
        raise ValueError("Published report and model record disagree")
    archive = read(f"{source}/epoch_metrics.json")
    keys = (
        "epoch",
        "train_loss",
        "val_loss",
        "val_miou",
        "buildings_iou",
        "vegetation_iou",
        "paved_iou",
        "epoch_seconds",
    )
    rows = {
        r["epoch"]: {
            **{k: r[k] for k in keys},
            "rates": r["learning_rates"],
            "monitor_miou": (r.get("monitor") or {}).get("miou"),
            "source": "Colab",
        }
        for r in archive
    }
    recovery = ROOT / experiment / "kaggle-recovery"
    with (recovery / "recovered_epochs_36_40.csv").open() as stream:
        for r in csv.DictReader(stream):
            epoch = int(r["epoch"])
            rows[epoch] = {
                **{k: float(r[k]) for k in keys},
                "epoch": epoch,
                "source": "Kaggle (rounded)",
            }
    completed = int(
        re.search(
            r"Progress: (\d+)/",
            (recovery / "final_summary.txt").read_text(encoding="utf8"),
        )[1]
    )
    manifest = read("configs/data/splits.json")
    params = read(f"{source}/metadata.json")["parameters"]
    recipe = read(f"{source}/config.json")
    groups = [f"encoder_{i}_decay" for i in range(1, 6)] + ["decoder_head_decay"]
    peaks = [*recipe["encoder_peak_rates"], recipe["learning_rate"]]
    lr_rows = []
    for epoch in range(1, completed + 1):
        recorded = rows.get(epoch, {}).get("rates")
        values = (
            [recorded[k] for k in groups]
            if recorded
            else [p * lr_fraction(epoch - 1, recipe) for p in peaks]
        )
        lr_rows.append(
            dict(
                epoch=epoch,
                source="Recorded" if recorded else "Scheduled",
                **dict(zip(groups, values)),
            )
        )
    return Science(
        reports=reports,
        release=record,
        recipe=recipe,
        learning_rates=lr_rows,
        baseline=read("app/assets/baseline-history.json"),
        v2_config=read("configs/finetune_v2.json"),
        environment=read(f"{source}/metadata.json")["provenance"],
        contract=read("configs/data/label_contract.json"),
        partitions=manifest["summary"],
        parameters={k: v for k, v in params.items() if isinstance(v, int)},
        epochs=completed,
        history=[
            rows.get(i, {"epoch": i, "source": "Unavailable"})
            for i in range(1, completed + 1)
        ],
        v2={"best_epoch": 8, "validation_miou": 0.778679, "source": "Project record"},
        demo=read("app/assets/demo.json"),
    )
