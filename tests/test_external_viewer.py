"""External inference edge geometry, normalization and file discovery."""
import numpy as np
import torch

from data_pipeline.labels import IMAGENET_MEAN, IMAGENET_STD
from segmentation.external_viewer import external_images
from segmentation.image_viewer import stitch


def test_edge_padding_and_normalized_tile_coordinates():
    rng = np.random.default_rng(8)
    rgb = rng.integers(0, 256, (131, 257, 3), dtype=np.uint8)
    padded = np.pad(rgb, ((0, 125), (0, 127), (0, 0)), mode="edge")
    tiles = iter((y, x) for y in (0, 128) for x in (0, 128, 256))

    def classify(batch):
        y, x = next(tiles)
        pixels = padded[y:y+128, x:x+128]
        expected = (pixels / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        np.testing.assert_allclose(batch[0].permute(1, 2, 0), expected, atol=4e-7)
        return torch.from_numpy(pixels.argmax(2))[None]

    np.testing.assert_array_equal(stitch(rgb, classify), rgb.argmax(2))
    assert next(tiles, None) is None


def test_external_choices(tmp_path):
    assert external_images(tmp_path / "missing") == []
    for name in ("b.JPEG", "A.png", "c.jpg", "notes.txt"):
        (tmp_path / name).touch()
    (tmp_path / "folder.png").mkdir()
    assert [p.name for p in external_images(tmp_path)] == ["A.png", "b.JPEG", "c.jpg"]
