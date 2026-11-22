import json
from pathlib import Path

import numpy as np
import pytest
import torch

from data_pipeline.dataset import normalize_rgb
from data_pipeline.labels import CLASS_COLORS
from segmentation.evaluation import confusion, load_best, metrics, panels, rgb_pixels


def test_global_metrics_and_ignore():
    target = torch.tensor([0, 1, 1, 255])
    prediction = torch.tensor([0, 0, 1, 2])
    matrix = confusion(target, prediction)
    assert matrix.tolist() == [[1, 0, 0], [1, 1, 0], [0, 0, 0]]
    scores = metrics(matrix)
    assert list(scores["iou"].values()) == [0.5, 0.5, None]
    assert scores["miou"] == 0.5 and scores["pixel_accuracy"] == pytest.approx(2/3)
    assert metrics(matrix * 0)["miou"] is None


def test_rgb_and_palette():
    rgb = np.random.default_rng(42).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    image = normalize_rgb(rgb)
    assert np.array_equal(rgb_pixels(image), rgb)
    pred = torch.arange(128).repeat(128, 1) % 3
    target = pred.clone()
    target[0, 0] = 255
    sheet = np.array(panels(image, target, pred))
    assert sheet[24, 128, 3] == 0
    assert sheet[24, 256:259, :3].tolist() == [list(c) for c in CLASS_COLORS]


def test_incompatible_checkpoint(tmp_path):
    path = tmp_path / "fixture.pt"
    torch.save(dict(epoch=14, best_epoch=14, provenance={"model": "wrong"}), path)
    with pytest.raises(ValueError, match="epoch-15"):
        load_best(path)


def test_visualization_cells_compile():
    notebook = json.loads(Path("notebooks/test_visualization.ipynb").read_bytes())
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")


def test_full_image_reconstruction():
    from segmentation.image_viewer import stitch

    yy, xx = np.indices((512, 512))
    ids = ((xx // 41 + yy // 73) % 3).astype(np.uint8)
    rgb = np.repeat((ids * 100)[:, :, None], 3, axis=2)
    seen = []

    def tile_predict(batch):
        seen.append(batch.shape)
        return torch.from_numpy(rgb_pixels(batch[0])[:, :, 0].copy())[None].long() // 100

    assert np.array_equal(stitch(rgb, tile_predict).numpy(), ids)
    assert len(seen) == 16 and all(s == (1,3,128,128) for s in seen)


def test_viewer_gate(tmp_path):
    from segmentation.image_viewer import official_report

    path = tmp_path / "metrics.json"
    assert official_report(path, {}) is None
    path.write_text('{"complete": false}')
    with pytest.raises(ValueError, match="incomplete"):
        official_report(path, {})
