import io
import json
import zipfile

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from app.backend import density, los


@pytest.mark.parametrize(
    ("counts", "expected"),
    [([8, 0, 0], 100), ([0, 8, 0], 40), ([0, 0, 8], 0), ([4, 4, 0], 70)],
)
def test_weighted_index(counts, expected):
    ids = np.repeat(np.arange(3, dtype=np.uint8), counts).reshape(2, 4)
    grid = density.analyze(ids, density.Settings())
    c = next(density.cells(grid))
    assert (
        c["weighted_percent"] == grid.global_weighted_percent == pytest.approx(expected)
    )
    assert c["obstacle_percent"] == 100 * (counts[0] + counts[1]) / 8


def test_weighted_edges():
    ids = np.zeros((7, 9), np.uint8)
    ids[:, -1] = 1
    g = density.analyze(ids, density.Settings(size=8, wb=0.8, wv=0.2, wp=0.1))
    assert g.global_weighted_percent == pytest.approx(100 * (56 * 0.8 + 7 * 0.2) / 63)
    assert [c["weighted_percent"] for c in density.cells(g)] == [80, 20]
    for kw in [
        dict(wp=-0.1),
        dict(wb=1.1),
        dict(wv=0.1, wp=0.2),
        dict(wv=0.8, wb=0.7),
        dict(wb=float("nan")),
    ]:
        with pytest.raises(ValidationError):
            density.Settings(**kw)


def test_clear_range_and_limits():
    ids = np.full((5, 9), 2, np.uint8)
    mask, s = los.analyze(ids, 0, 0, 3, 1)
    yy, xx = np.indices(ids.shape)
    valid = (xx**2 + yy**2) <= 9
    assert np.all(mask[valid] == 0) and np.all(mask[~valid] == 3)
    assert s["evaluated"] == valid.sum() and s["classes"][0]["percent"] == 100
    assert s["unevaluated"] + s["evaluated"] == ids.size
    with pytest.raises(ValueError):
        los.inspect_ray(ids, 0, 0, 4, 0, 3)
    with pytest.raises(ValueError, match="budget"):
        los.analyze(np.full((512, 512), 2, np.uint8), 10, 10, 512, 1)


def test_wall_vegetation_corner_and_endpoints():
    ids = np.full((5, 9), 2, np.uint8)
    ids[:, 3] = 1
    ids[:, 5] = 0
    m, s = los.analyze(ids, 1, 2, 12, 1)
    assert m[2].tolist() == [0, 0, 0, 1, 1, 2, 2, 2, 2]
    assert sum(x["percent"] for x in s["classes"][:3]) == pytest.approx(100)
    ray = los.inspect_ray(ids, 1, 2, 8, 2, 12)
    assert ray["encountered"] == [0, 1, 2] and ray["classification"] == los.NAMES[2]
    assert ray["path"][-1] == (8, 2)
    ids = np.full((5, 5), 2, np.uint8)
    ids[0, 1] = 0
    assert los.inspect_ray(ids, 0, 0, 4, 4, 6)["classification"] == los.NAMES[2]
    assert set(los.supercover(0, 0, 4, 4)) == set(los.supercover(4, 4, 0, 0))
    for point in [(1, 0), (-1, 2), (6, 2)]:
        with pytest.raises(ValueError):
            los.analyze(ids, *point, 3, 1)
    ids[0, 1] = 1
    with pytest.raises(ValueError):
        los.analyze(ids, 1, 0, 3, 1)


def test_coarse_native_exports():
    ids = np.full((11, 17), 2, np.uint8)
    ids[2, 3] = 0
    m, s = los.analyze(ids, 5, 5, 5, 4)
    assert s["estimated"] and m[2, 3] == 2 and m[5, 5] == 0
    yy, xx = np.indices(m.shape)
    assert np.array_equal(m != 3, (xx - 5) ** 2 + (yy - 5) ** 2 <= 25)
    buf = io.BytesIO()
    Image.new("RGB", (17, 11), (42, 23, 89)).save(buf, "PNG")
    content, _, _ = los.deliver(m, s, buf.getvalue(), "zip", 0)
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        ms = Image.open(io.BytesIO(z.read("map.png")))
        np.testing.assert_array_equal(np.asarray(ms), m)
        assert Image.open(io.BytesIO(z.read("overlay.png"))).getpixel((3, 2)) == (
            42,
            23,
            89,
        )
        assert json.loads(z.read("statistics.json"))["observer"] == [5, 5]
        assert len(z.read("statistics.csv").splitlines()) == 5
