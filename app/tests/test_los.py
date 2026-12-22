import io
import json
import zipfile

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from app.backend import density, los, placement
from app.backend.visibility import AssumedGeometry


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
    assert m[2].tolist() == [0, 0, 0, 0, 0, 2, 2, 2, 2]
    assert sum(x["percent"] for x in s["classes"][:3]) == pytest.approx(100)
    ray = los.inspect_ray(ids, 1, 2, 8, 2, 12)
    assert ray["encountered"] == [0, 1, 2] and ray["classification"] == los.NAMES[2]
    assert ray["path"][-1] == (8, 2)
    ids = np.full((5, 5), 2, np.uint8)
    ids[0, 1] = 0
    assert los.inspect_ray(ids, 0, 0, 4, 4, 6)["classification"] == los.NAMES[2]
    assert set(los.supercover(0, 0, 4, 4)) == set(los.supercover(4, 4, 0, 0))
    for point in [(-1, 2), (6, 2)]:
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
        assert len(z.read("statistics.csv").splitlines()) == 3


@pytest.mark.parametrize("shape", [(512, 512), (711, 1035), (840, 1500), (1499, 701)])
def test_native_display_reconstruction_and_ray_counts(shape):
    from app.backend.visibility import UNASSESSED, Visibility

    h, w = shape
    ids = np.full(shape, 2, np.uint8)
    ids[:, w // 2 : w // 2 + 12] = 0
    before = ids.copy()
    radius = int(np.ceil(np.hypot(h, w)))
    engine = Visibility(ids)
    stride = engine.display_stride(radius)
    assert (stride == 1) == (shape == (512, 512))
    x, y = w // 4, h // 2
    image, stats = los.analyze(ids, x, y, radius, 64)
    assert set(np.unique(image)) == {0, 2}
    # Whole strips on both sides of the wall must remain continuous.
    assert (image[:, : w // 2 - stride] == 0).all() and (
        image[:, w // 2 + stride :] == 2
    ).all()
    points = [
        ((i + min(w, i + 64) - 1) // 2, (j + min(h, j + 64) - 1) // 2)
        for i in range(0, w, 64)
        for j in range(0, h, 64)
    ]
    assert stats["rays"] == len(points)
    assert stats["clear_fraction"] == pytest.approx(
        sum(tx < w // 2 for tx, _ in points) / len(points)
    )
    assert stats["evaluated"] == len(range(0, w, stride)) * len(
        range(0, h, stride)
    ) + sum(bool(tx % stride or ty % stride) for tx, ty in points)
    assert sum(c["pixels"] for c in stats["classes"]) == stats["evaluated"]
    assert stats["unevaluated"] == ids.size - stats["evaluated"]
    assert (
        los.inspect_ray(ids, x, y, w // 2, y, radius)["classification"] == "Obstructed"
    )
    assert (
        los.inspect_ray(ids, x, y, w // 2 - 1, y, radius)["classification"] == "Clear"
    )
    assert not (image == UNASSESSED).any()
    np.testing.assert_array_equal(before, ids)


def test_nearest_neighbors_preserve_unknowns_roofs_and_radius(monkeypatch):
    import base64

    from app.backend import placement, visibility

    mask = np.full((23, 31), 2, np.uint8)
    mask[10:14, 10:14] = 0
    engine = visibility.Visibility(mask)
    monkeypatch.setattr(engine, "display_stride", lambda radius: 3)
    raw = engine.image(12, 12, 10, True)
    raw[6 + 2, 6 + 2] = visibility.UNASSESSED
    before = raw.copy()
    view = engine.display(raw, 12, 12, 10, True)
    assert np.all(view[7:10, 7:10] == visibility.UNASSESSED)
    assert np.all(view[mask == 0] == visibility.UNASSESSED)
    yy, xx = np.indices(mask.shape)
    assert (view[(xx - 12) ** 2 + (yy - 12) ** 2 > 100] == visibility.UNASSESSED).all()
    np.testing.assert_array_equal(raw, before)
    png = placement.visibility_map(engine, {"x": 12, "y": 12})
    result = np.asarray(Image.open(io.BytesIO(base64.b64decode(png.split(",")[1]))))
    assert np.all(result[mask == 0] == visibility.UNASSESSED)
    assert np.all(result[:8, :] == 0)


def test_assumed_roof_ground_and_transient_intersections():
    ids = np.full((128, 192), 2, np.uint8)
    ids[10:50, 10:50] = 0
    ids[10:50, 95:135] = 0
    ids[76:82, 55:70] = 0  # car-sized prediction surrounded by paving
    ids[70:92, 110:120] = 1
    mask = placement.obstruction_mask(ids, placement.prepare_roofs(ids)[0])
    assert mask[78, 60] == 2 and ids[78, 60] == 0

    def inspect(x, y, building=10, mount=5, receiver=1.5):
        scenario = AssumedGeometry(mask, building, mount, receiver)
        ray = los.inspect_ray(mask, x, y, 180, y, 240, scenario)
        overlay, stats = los.analyze(mask, x, y, 240, 8, scenario)
        assert los.NAMES[overlay[y, 180]] == ray["classification"]
        assert stats["geometry"] == ray["geometry"]
        return ray

    ground = inspect(2, 30, mount=20)
    assert ground["elevation"]["tx_m"] == 20
    assert ground["elevation"]["rx_m"] == 1.5
    assert ground["elevation"]["first_hit"]["x"] == 99
    assert inspect(2, 30, building=4, mount=20)["classification"] == "Clear"
    roof = inspect(22, 30)
    assert roof["elevation"]["tx_m"] == 15
    assert roof["elevation"]["first_hit"]["x"] == 95
    assert inspect(22, 30, mount=40)["classification"] == "Clear"
    assert inspect(22, 30, receiver=12)["classification"] == "Clear"
    assert inspect(2, 78)["classification"] == "Clear"
    result = placement.evaluate(ids, AssumedGeometry(mask, 10, 5, 1.5))
    site = result["recommendation"]
    assert mask[site["y"], site["x"]] == 0
    assert result["geometry"]["mode"] == "assumed"
    assert result["suppressed_pixels"] == 90


def test_uniform_height_cases_and_descending_ray_on_host():
    mask = np.full((40, 100), 2, np.uint8)
    mask[4:35, 30:60] = 0

    def inspect(x, target, height=15, mount=10, rx=1.5):
        geometry = AssumedGeometry(mask, height, mount, rx)
        ray = los.inspect_ray(mask, x, 20, target, 20, 110, geometry)
        pixels, stats = los.analyze(mask, x, 20, 110, 2, geometry)
        assert los.NAMES[pixels[20, target]] == ray["classification"]
        expected_tx = mount + (height if mask[20, x] == 0 else 0)
        assert stats["effective_tx_m"] == ray["elevation"]["tx_m"] == expected_tx
        assert ray["elevation"]["rx_m"] == rx
        return ray

    assert inspect(5, 25)["classification"] == "Clear"
    assert inspect(5, 90)["elevation"]["first_hit"]["x"] == 30
    assert inspect(5, 90, height=3)["classification"] == "Clear"
    pixels, stats = los.analyze(mask, 5, 20, 110, 2, AssumedGeometry(mask, 15, 20, 20))
    assert not pixels.any() and stats["clear_fraction"] == 1
    roof = inspect(32, 63)
    assert roof["elevation"]["tx_m"] == 25
    assert roof["elevation"]["rx_m"] == 1.5
    assert roof["elevation"]["first_hit"]["x"] == 46
    # At the last roof pixel (59), the shorter ray has already dipped below 5 m.
    assert inspect(32, 63, height=5)["classification"] == "Obstructed"
    assert inspect(32, 80, height=15)["classification"] == "Obstructed"
    assert inspect(32, 80, height=5)["classification"] == "Clear"
    assert inspect(32, 90, height=6)["classification"] == "Clear"
