"""Automatic rooftop selection, shared rays and single-site exports."""

import base64
import csv
import io
import json
import math
import zipfile
from collections import defaultdict

import numpy as np
import pytest
from PIL import Image

from app.backend import placement


def scene():
    ids = np.full((80, 120), 2, np.uint8)
    ids[4:40, 4:46] = 0
    ids[55:75, 90:110] = 0
    ids[:, 60:65] = 1
    ids[50:56, 20:32] = 0
    return ids


def test_rooftop_ray_skips_only_initial_building():
    def ray(mask, *args):
        return placement.Visibility(mask).ray(*args)

    ids = np.array([[0, 0, 0, 2, 1, 2, 0, 2], [0, 0, 0, 0, 0, 0, 0, 0]], np.uint8)
    assert ray(ids, 0, 0, 3, 0) == 0
    assert ray(ids, 0, 0, 5, 0) == 0
    # Both ends of this U are the same connected building.
    assert ray(ids, 0, 0, 7, 0) == 2
    ids = np.array([[0, 2, 2], [0, 2, 2], [2, 2, 2]], np.uint8)
    assert ray(ids, 0, 0, 2, 2) == ray(ids.T, 0, 0, 2, 2) == 0
    ids[2, 1] = 0
    assert ray(ids, 0, 0, 2, 2) == 2


@pytest.mark.parametrize("scale", [1, 2])
def test_suppression_is_selective_and_roofs_have_clearance(scale):
    ids = np.full((256, 256), 2, np.uint8)
    ids[10:50, 10:50] = 0
    ids[80:86, 30:42] = 0  # isolated car-like blob
    ids[90:100, 100:110] = 0  # square structure
    ids[120:124, 10:200] = 0  # narrow wall, enough area but no usable interior
    ids[150:190, 50:100] = 1
    ids[165:171, 62:74] = 0  # same shape in vegetation
    ids[0:6, 70:82] = 0  # cropped at image boundary
    ids = np.repeat(np.repeat(ids, scale, axis=0), scale, axis=1)
    before = ids.copy()
    expected = ids.copy()
    expected[80 * scale : 86 * scale, 30 * scale : 42 * scale] = 2
    corrected, cores, seeds = placement.prepare_roofs(ids)
    np.testing.assert_array_equal(ids, before)
    np.testing.assert_array_equal(corrected, expected)
    assert len(seeds) == 1
    y, x = np.nonzero(cores)
    assert min(y.min(), x.min()) >= 10 * scale + 6 * scale
    assert max(y.max(), x.max()) < 50 * scale - 6 * scale
    assert np.all(ids[cores > 0] == 0)
    assert (
        placement.Visibility(corrected).ray(
            30 * scale, 30 * scale, 30 * scale, 115 * scale
        )
        == 0
    )
    assert (
        placement.Visibility(corrected).ray(
            30 * scale, 30 * scale, 30 * scale, 130 * scale
        )
        == 2
    )


def test_identical_targets_all_roofs_global_score_and_no_mask_changes(monkeypatch):
    ids = scene()
    before = ids.copy()
    mask, cores, seeds = placement.prepare_roofs(ids)
    assert len(seeds) == 2
    seen = defaultdict(list)
    original = placement.Visibility.ray

    def trace(pixels, x, y, tx, ty):
        seen[x, y].append((tx, ty))
        return original(pixels, x, y, tx, ty)

    monkeypatch.setattr(placement.Visibility, "ray", trace)
    # Force both roofs into one coarse cell to verify independent core seeding.
    grid_step = placement.grid_step
    monkeypatch.setattr(
        placement,
        "grid_step",
        lambda h, w, n: max(h, w) if n == 49 else grid_step(h, w, n),
    )
    best, targets, step = placement.find_best(mask, cores, seeds)
    assert set(seeds) <= seen.keys()
    assert all(cores[y, x] and rays == targets for (x, y), rays in seen.items())
    assert all(mask[y, x] != 0 for x, y in targets)
    assert len(targets) <= 1024
    assert (
        min(x for x, _ in targets) < step
        and max(x for x, _ in targets) >= ids.shape[1] - step
    )
    engine = placement.Visibility(mask)
    assert best == min(
        (
            -sum(original(engine, x, y, tx, ty) == 0 for tx, ty in targets)
            / len(targets),
            -len(targets),
            y,
            x,
        )
        for x, y in seen
    )
    result = placement.evaluate(ids)
    site = result["recommendation"]
    assert result["radius"] == math.hypot(120, 80)
    assert (site["x"], site["y"]) == (best[3], best[2])
    assert site["total_rays"] == len(targets)
    assert site["los_fraction"] == -best[0]
    d = (36 * 42 + 20 * 20 + 0.4 * 5 * 80) / ids.size
    assert result["suppressed_pixels"] == 72
    assert site["density_fraction"] == pytest.approx(d)
    assert site["score"] == pytest.approx(100 * (0.75 * (-best[0]) + 0.25 * (1 - d)))
    np.testing.assert_array_equal(ids, before)


def test_ties_prefer_lowest_y_then_x_and_are_repeatable():
    ids = np.full((48, 48), 2, np.uint8)
    ids[4:44, 4:44] = 0
    mask, cores, seeds = placement.prepare_roofs(ids)
    best, targets, _ = placement.find_best(mask, cores, seeds)
    y, x = np.argwhere(cores)[0]
    assert best == (-1, -len(targets), y, x)
    assert placement.find_best(mask, cores, seeds)[0] == best


@pytest.mark.parametrize("fill", [0, 1, 2])
def test_no_eligible_roof_or_no_outdoor_targets(fill):
    ids = np.full((70, 80), fill, np.uint8)
    if fill == 2:
        ids[15:21, 30:42] = 0
        ids[40:43, :] = 0
    result = placement.evaluate(ids)
    assert result["recommendation"] is None
    assert result["map"] is None and result["message"]
    assert "sites" not in result


def test_invalid_mask():
    with pytest.raises(ValueError):
        placement.evaluate(np.array([[255]], np.uint8))


def test_exports_match_single_winner_and_full_image_overlay():
    result = placement.evaluate(scene())
    raw = io.BytesIO()
    Image.new("RGB", (120, 80), (12, 34, 56)).save(raw, "PNG")
    archive, _ = placement.export(result, raw.getvalue(), "zip")
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        metadata = json.loads(z.read("antenna-placement.json"))
        assert metadata == {k: v for k, v in result.items() if k != "map"}
        assert "sites" not in metadata and "vehicles" not in metadata
        rows = list(
            csv.DictReader(io.StringIO(z.read("antenna-placement.csv").decode()))
        )
        assert rows == [{k: str(v) for k, v in result["recommendation"].items()}]
        assert Image.open(io.BytesIO(z.read("antenna-placement.png"))).size == (120, 80)
        assert z.read("rooftop-los.png") == base64.b64decode(
            result["map"].split(",")[1]
        )
        with Image.open(io.BytesIO(z.read("rooftop-los.png"))) as im:
            assert im.info["transparency"] == 3
            mask, _, _ = placement.prepare_roofs(scene())
            assert np.array_equal(np.array(im) == 3, mask == 0)
            site = result["recommendation"]
            rays = [
                im.getpixel(t) for t in placement.grid_points(mask != 0, result["step"])
            ]
            assert rays.count(0) == site["clear_rays"]
            assert len(rays) == site["total_rays"]
