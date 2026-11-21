"""Opt-in real-data integration, kept outside the default CI workload."""

import os

import pytest
import torch

from data_pipeline import build_dataloaders
from segmentation.model import VGGUNet


@pytest.mark.skipif(
    os.environ.get("POTSDAM_MODEL_INTEGRATION") != "1",
    reason="enable explicitly on a materialized Potsdam checkout",
)
def test_real_validation_batch():
    torch.set_num_threads(2)
    loaders = build_dataloaders(
        "dataset/Potsdam_Dataset/potsdamRGB", "configs/data/splits.json"
    )
    images, masks = next(iter(loaders["val"]))
    with torch.inference_mode():
        logits = VGGUNet(weights=None).eval()(images)
    assert logits.shape == (1, 3, 128, 128)
    assert masks.shape == (1, 128, 128) and masks.dtype == torch.int64
    assert torch.isfinite(logits).all() and set(masks.unique().tolist()) <= {
        0,
        1,
        2,
        255,
    }
