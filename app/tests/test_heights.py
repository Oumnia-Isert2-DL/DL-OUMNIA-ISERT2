"""Synthetic geometry with known inputs, independent of the released model."""

import json
import math

import numpy as np
import pytest

from app.backend import heights, los, placement
from app.backend.visibility import Visibility
from app.tests.browser_fixture import synthetic


@pytest.mark.parametrize("rotation", range(4))
def test_relative_lengths_and_automatic_direction(rotation):
    rgb, ids = map(lambda a: np.rot90(a, rotation), synthetic())
    before = rgb.copy(), ids.copy()
    survey = heights.analyze(rgb, ids)
    assert survey.direction == pytest.approx((-90 * rotation) % 360)
    assert sorted(r["length_px"] for r in survey.rows) == [15, 30]
    assert sorted(r["relative_index"] for r in survey.rows) == [50, 100]
    assert survey.summary()["estimated"] == 2
    assert survey.shadow.sum() == 45 * 38
    assert all("height_m" not in r for r in survey.rows)
    np.testing.assert_array_equal(rgb, before[0])
    np.testing.assert_array_equal(ids, before[1])


def test_robust_length():
    rgb, ids = synthetic()
    rgb[20:23, 85:92] = 200
    survey = heights.analyze(rgb, ids)
    assert survey.rows[0]["length_px"] == pytest.approx(30, abs=0.15)
    assert 30 <= survey.rows[0]["profiles"] <= 35


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "direction",
        "truncated",
        "overlap",
        "inconsistent",
        "short",
        "fragmented",
        "vegetation",
        "roof",
        "weak",
        "saturated",
    ],
)
def test_reject_unreliable_shadow(problem):
    rgb, ids = synthetic()
    if problem == "missing":
        rgb[:] = 200
    elif problem == "direction":
        rgb[20:58, 62:92] = 200
        rgb[58:88, 16:62] = 55
    elif problem == "truncated":
        rgb[20:58, 92:] = 55
    elif problem == "overlap":
        ids[5:20, 75:110] = 0
    elif problem == "inconsistent":
        rgb[20:39, 71:92] = 200
    elif problem == "short":
        rgb[20:58, 64:92] = 200
    elif problem == "fragmented":
        rgb[35:39, 62:92] = 200
    elif problem == "vegetation":
        ids[20:58, 62:92] = 1
    elif problem == "roof":
        ids[20:58, 62:92] = 0
    elif problem == "weak":
        rgb[20:58, 62:92] = 188
    elif problem == "saturated":
        rgb[20:58, 62:92] = [2, 65, 4]
    survey = heights.analyze(rgb, ids)
    assert survey.summary()["estimated"] == 0
    assert not survey.shadow.any()
    assert all(
        r["relative_index"] is None and r["length_px"] is None for r in survey.rows
    )


def metric(survey, mount=2, receiver=1.5, vegetation=None):
    # Synthetic elevations are supplied as separate arrays, never from the survey.
    values = np.zeros(survey.mask.shape)
    for i, row in enumerate(survey.rows, 1):
        values[survey.labels == i] = row["height_m"]
    values[survey.mask == 1] = vegetation
    return heights.Geometry(
        survey.mask, reference=(values, values), mount=mount, receiver=receiver
    )


def profile(height, vegetation=False, host=8):
    mask = np.full((3, 11), 2, np.uint8)
    labels = np.zeros_like(mask)
    mask[1, [0, 5]] = 0
    labels[1, [0, 5]] = [1, 2]
    if vegetation:
        mask[1, 2] = 1
    return heights.Survey(
        mask, labels, None, [{"height_m": host}, {"height_m": height}], None
    )


@pytest.mark.parametrize("height, expected", [(5, 0), (5.75, 2), (15, 2), (None, 3)])
def test_midpoint_intersection(height, expected):
    # Tx = 8 + 2, Rx = 1.5. Exactly 5.75 m intersects at half the distance.
    survey = profile(height)
    geometry = metric(survey)
    mask = survey.mask
    assert Visibility(mask, geometry).ray(0, 1, 10, 1) == expected
    exact = los.inspect_ray(mask, 0, 1, 10, 1, 11, geometry)
    assert exact["classification"] == los.NAMES[expected]
    grid, stats = los.analyze(mask, 0, 1, 11, 1, geometry)
    assert grid[1, 10] == expected
    assert stats["unevaluated"] == int((grid == 3).sum())


@pytest.mark.parametrize("missing_x", [0, 5, 10])
def test_missing_elevation_is_transparent_and_json_safe(missing_x):
    mask = np.full((3, 11), 2, dtype=np.uint8)
    mask[:, 0] = 0
    mask[:, 5] = 1
    surface = np.zeros(mask.shape)
    surface[:, 0] = 8
    surface[:, missing_x] = np.nan
    geometry = heights.Geometry(mask, (surface, surface))
    ray = los.inspect_ray(mask, 0, 1, 10, 1, 11, geometry)
    assert ray["classification"] == "Unassessed"
    json.dumps(ray, allow_nan=False)
    grid, _ = los.analyze(mask, 0, 1, 11, 1, geometry)
    assert grid[1, 10] == 3


def test_no_synthetic_elevation_from_pixel_lengths():
    survey = heights.analyze(*synthetic())
    assert survey.summary()["estimated"] == 2
    with pytest.raises(TypeError):
        heights.Geometry(survey)

    def trace(s, **params):
        return Visibility(s.mask, metric(s, **params)).ray(0, 1, 10, 1)

    assert trace(profile(5, vegetation=True)) == 3
    assert trace(profile(5, vegetation=True), vegetation=9) == 2
    assert trace(profile(5, vegetation=True), vegetation=3) == 0
    assert trace(profile(6, vegetation=True)) == 2
    assert trace(profile(6), mount=4) == 0
    assert trace(profile(6), receiver=5) == 0
    assert trace(profile(6, host=None)) == 3


def test_recomputed_winner_same_full_image_targets_and_original_mask():
    rgb, ids = synthetic()
    # A tall hedge affects the height-aware search but cannot block the 2D fallback.
    ids[72:, 150:154] = 1
    before = ids.copy()
    surface = np.where(
        ids == 1,
        8.0,
        np.where(ids == 0, np.where(np.indices(ids.shape)[1] < 90, 15.0, 7.5), 0.0),
    )
    geometry = heights.Geometry(ids, reference=(surface, surface), mount=2)
    flat = placement.evaluate(ids)["recommendation"]
    result = placement.evaluate(ids, geometry)
    best = result["recommendation"]
    assert placement.evaluate(ids, geometry)["recommendation"] == best
    assert (flat["x"], flat["y"]) != (best["x"], best["y"])
    assert result["radius"] == math.hypot(*ids.shape)
    _, cores, _ = placement.prepare_roofs(ids)
    assert cores[best["y"], best["x"]] > 0
    targets = placement.grid_points(geometry.mask != 0, result["step"])
    assert len(targets) == best["total_rays"] == flat["total_rays"]
    assert {(x >= 96, y >= 64) for x, y in targets} == {
        (True, True),
        (True, False),
        (False, True),
        (False, False),
    }

    def count(site):
        # On these separated rectangular roofs, subtract only the first roof run.
        from app.backend import los

        total = 0
        for x, y in targets:
            dx, dy = x - site["x"], y - site["y"]
            tx = geometry.surface[site["y"], site["x"]] + geometry.mount
            on_roof = True
            for px, py in los.supercover(
                site["x"], site["y"], x, y, rooftop=geometry.mask
            ):
                on_roof = on_roof and geometry.mask[py, px] == 0
                if on_roof or geometry.mask[py, px] == 2:
                    continue
                t = ((px - site["x"]) * dx + (py - site["y"]) * dy) / (
                    dx * dx + dy * dy
                )
                if geometry.surface[py, px] >= tx + t * (geometry.receiver - tx):
                    break
            else:
                total += 1
        return total

    assert count(best) == best["clear_rays"] > count(flat)
    assert best["clear_rays"] + best["obstructed_rays"] == len(targets)
    assert best["score"] == pytest.approx(
        100
        * (0.75 * count(best) / len(targets) + 0.25 * (1 - result["density_fraction"]))
    )
    assert best["unassessed_rays"] == 0
    absent = np.full(ids.shape, np.nan)
    unknown = placement.evaluate(ids, heights.Geometry(ids, reference=(absent, absent)))
    assert unknown["all_uncertain"] and "uncertain" in unknown["message"]
    assert unknown["recommendation"] is None and unknown["map"] is None
    assert "score" not in unknown
    np.testing.assert_array_equal(ids, before)


def test_reference_xy_ground_and_surface_take_priority():
    survey = profile(5)
    # The shadow would clear, but the rising ground makes the surface intersect.
    agl = np.zeros(survey.mask.shape)
    agl[1, 0], agl[1, 5] = 8, 4
    ground = np.full_like(agl, 30)
    ground[1, 5], ground[1, 10] = 33, 32
    geo = heights.Geometry(survey.mask, mount=2, reference=(ground + agl, agl))
    audit = {}
    assert Visibility(survey.mask, geo).ray(0, 1, 10, 1, audit) == 2
    assert (audit["tx_m"], audit["rx_m"]) == (40, 33.5)
    hit = audit["first_hit"]
    assert (hit["x"], hit["y"], hit["t"]) == (5, 1, 0.5)
    assert (hit["surface_m"], hit["ray_m"]) == (37, 36.75)
    assert "assumed_building" not in geo.settings
    survey.mask[1, 5] = 1
    assert Visibility(survey.mask, geo).ray(0, 1, 10, 1) == 2
    ground[1, 5] = 30
    low = heights.Geometry(survey.mask, mount=2, reference=(ground + agl, agl))
    assert Visibility(survey.mask, low).ray(0, 1, 10, 1) == 0


def test_reference_requires_exact_rgb_and_valid_cache(tmp_path):
    from pathlib import Path

    from PIL import Image

    from app.backend import elevation

    with Image.open(Path(__file__).parents[1] / "assets" / "demo.png") as image:
        assert elevation.matches(image)
        assert not elevation.matches(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    path = tmp_path / "invalid.bin"
    assert elevation.load(True, path) is None
    path.write_bytes(bytes(512 * 512 * 4))
    assert elevation.load(True, path) is None
    assert elevation.load(False) is None


def test_host_relaxation_checks_every_later_obstacle():
    # The 8 m roof intersects at x=3. At x=7 the ray is 4.05 m above ground.
    def trace(kind, height):
        survey = profile(height)
        survey.mask[1] = [0, 0, 0, 0, 0, 2, 2, kind, 2, 2, 2]
        survey.labels[1] = [1, 1, 1, 1, 1, 0, 0, 2 if kind == 0 else 0, 0, 0, 0]
        geo = metric(survey, vegetation=height if kind == 1 else None)
        args = 0, 1, 10, 1
        code = Visibility(survey.mask, geo).ray(*args)
        assert (
            los.inspect_ray(survey.mask, *args, 11, geo)["classification"]
            == los.NAMES[code]
        )
        return code

    assert trace(2, None) == 0
    assert trace(0, 4) == trace(1, 4) == 0
    assert trace(0, 5) == 2
    assert trace(1, 5) == 2
    assert trace(0, None) == trace(1, None) == 3


def test_touching_roof_height_step_valley_and_host_reentry():
    survey = profile(8)
    survey.mask[1, :9] = 0
    survey.labels[1, :9] = 1

    def trace(heights_m):
        agl = np.zeros_like(survey.mask, dtype=float)
        agl[1, :9] = heights_m
        geo = heights.Geometry(survey.mask, mount=2, reference=(agl, agl))
        return Visibility(survey.mask, geo).ray(0, 1, 10, 1)

    assert trace([8] * 9) == 0
    assert trace([8] * 5 + [12] * 4) == 2
    assert trace([8, 8, 8, 7.5, 7, 7.5, 8, 8, 8]) == 2
    # Same building and same height, with a paved gap on the ray.
    survey.mask[0, 4:7] = 0
    survey.mask[1, 5] = 2
    assert trace([8] * 9) == 2


def test_merged_equal_height_roofs_with_narrow_connection():
    mask = np.full((15, 32), 2, np.uint8)
    mask[2:13, 1:12] = mask[2:13, 17:28] = 0
    mask[7, 12:17] = 0
    labels = (mask == 0).astype(np.int32)
    survey = heights.Survey(mask, labels, None, [{"height_m": 12}], None)
    geo = metric(survey)
    assert Visibility(mask, geo).ray(5, 7, 31, 7) == 2


def test_suspected_vehicle_is_paving_even_with_a_high_surface():
    ids = np.full((128, 128), 2, np.uint8)
    ids[30:75, 10:50] = 0
    ids[50:56, 67:79] = 0
    survey = heights.analyze(np.full((128, 128, 3), 130, np.uint8), ids)
    assert survey.mask[53, 70] == 2 and ids[53, 70] == 0
    agl = np.where(ids == 0, 12.0, 0.0)
    geo = heights.Geometry(survey.mask, mount=2, reference=(agl, agl), original=ids)
    assert Visibility(survey.mask, geo).ray(25, 53, 127, 53) == 0


def test_shared_map_traces_each_target_in_a_coarse_sampling_cell():
    survey = profile(9)
    geo = metric(survey)
    grid, stats = los.analyze(survey.mask, 0, 1, 11, 5, geo)
    for y, x in np.argwhere(survey.mask == 2):
        ray = los.inspect_ray(survey.mask, 0, 1, int(x), int(y), 11, geo)
        assert los.NAMES[grid[y, x]] == ray["classification"]
    assert {row["name"] for row in stats["classes"]} == {"Clear", "Obstructed"}
    assert set(np.unique(grid)) == {0, 2, 3}
    assert los.render(grid).convert("RGBA").getpixel((0, 1))[3] == 0


def test_suspected_vehicle_with_mixed_classes_and_spurious_surface():
    ids = np.full((128, 128), 2, np.uint8)
    ids[30:75, 10:50] = 0
    ids[50:56, 67:79] = 0
    ids[56:58, 67:79] = 1
    before = ids.copy()
    survey = heights.analyze(np.full((128, 128, 3), 130, np.uint8), ids)
    agl = np.where(ids == 0, 12.0, 0.0)
    agl[56:58, 67:79] = 8
    geo = heights.Geometry(survey.mask, mount=2, reference=(agl, agl), original=ids)
    assert np.all(geo.mask[50:58, 67:79] == 2)
    assert Visibility(geo.mask, geo).ray(25, 56, 127, 56) == 0
    np.testing.assert_array_equal(ids, before)


def test_relative_roofs_only_and_rejected_audit_rows():
    rgb, ids = synthetic()
    ids[48:65, 145:168] = 0
    survey = heights.analyze(rgb, ids)
    view = heights.deliver(survey, None, "view", {})
    audit = json.loads(heights.deliver(survey, None, "json", {})[0])
    assert [r["id"] for r in view["buildings"]] == [1, 3]
    assert (
        len(audit["buildings"]) == 3 and audit["buildings"][1]["relative_index"] is None
    )
    roofs, shadows = map(np.asarray, heights.layers(survey))
    assert np.array_equal(roofs[:, :, 3] > 0, np.isin(survey.labels, [1, 3]))
    assert np.array_equal(shadows[:, :, 3] > 0, survey.shadow)
    assert shadows[56, 155, 3] == 0
