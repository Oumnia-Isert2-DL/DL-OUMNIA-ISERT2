"""Acceptance against a running local Studio; uses bundled public RGB only."""

import csv
import hashlib
import io
import json
import os
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil
import pytest
from PIL import Image

from data_pipeline.labels import CLASS_COLORS

PORT = int(os.environ.get("STUDIO_TEST_PORT", "8769"))
URL = f"http://127.0.0.1:{PORT}/api/"
ASSETS = Path(__file__).resolve().parents[1] / "assets"


def call(path, data=None, method=None):
    request = urllib.request.Request(URL + path, data=data, method=method)
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def js(*args, **kwargs):
    return json.loads(call(*args, **kwargs))


def raster(raw):
    with Image.open(io.BytesIO(raw)) as im:
        return np.array(im)


def check_assumed_upload(path, ids):
    """Independent endpoint changes on a segmented 301 x 187 RGB crop."""
    assert ids[51, 176] == 0 and ids[13, 11] == 2
    observer = "x=176&y=51"
    for mount, receiver, expected in [(10, 1.5, 2), (30, 1.5, 0), (10, 10, 0)]:
        settings = f"mode=assumed&building_height=12&mount={mount}&receiver={receiver}"
        params = f"{settings}&{observer}"
        inspected = js(path + f"/los/ray?{params}&tx=11&ty=13")
        geometry = inspected["geometry"]
        assert geometry["source"] == geometry["elevation_basis"] == "assumed"
        assert geometry["building_height"] == 12 and geometry["vegetation_height"] == 0
        assert "sha256" not in geometry and "reference" not in geometry
        elevation = inspected["elevation"]
        assert elevation["tx_m"] == 12 + mount and elevation["rx_m"] == receiver
        assert inspected["classification"] == ("Obstructed" if expected else "Clear")
        hit = elevation["first_hit"]
        if expected:
            assert hit["surface_m"] == 12 and hit["class_id"] == 0
            assert hit["ray_m"] == pytest.approx(
                (1 - hit["t"]) * (12 + mount) + hit["t"] * receiver
            )
        else:
            assert hit is None
        with zipfile.ZipFile(io.BytesIO(call(path + "/los/zip?" + params))) as z:
            assert json.loads(z.read("statistics.json"))["geometry"] == geometry
            assert raster(z.read("map.png"))[13, 11] == expected
            for name in ("map.png", "overlay.png"):
                with Image.open(io.BytesIO(z.read(name))) as png:
                    assert json.loads(png.info["geometry"]) == geometry
            row = next(csv.DictReader(io.StringIO(z.read("statistics.csv").decode())))
            assert row["elevation_basis"] == "assumed"
            assert float(row["receiver_m"]) == receiver
    invalid = [
        f"{field}={value}"
        for field in ("mount", "receiver", "building_height")
        for value in ("", "abc", "-1", "0", "1001", "nan", "inf", "-inf")
    ]
    for endpoint in ("/placement/json?", f"/los/json?{observer}&"):
        for bad in [*invalid, "mode=2d", "mode=height", "mode=auto"]:
            with pytest.raises(urllib.error.HTTPError) as error:
                call(path + endpoint + bad)
            assert error.value.code == 422


def check_historical_reference(ids):
    """Reproduce the V3.0.3 evidence independently of the active endpoints."""
    from app.backend import elevation, heights, los, placement

    pair = elevation.load(True, ASSETS.parent / "reference" / elevation.CACHE.name)
    assert pair is not None
    mask = placement.prepare_roofs(ids)[0]
    ref = heights.Geometry(mask, pair, original=ids)
    historical = placement.evaluate(ids, ref)
    site = historical["recommendation"]
    assert (site["x"], site["y"], site["clear_rays"]) == (161, 252, 171)
    assert round(site["los_fraction"] * 100, 2) == 85.07
    assert round(site["score"], 2) == 77.68
    lower = placement.evaluate(
        ids, heights.Geometry(mask, pair, mount=2, original=ids)
    )["recommendation"]
    assert (lower["x"], lower["y"], lower["clear_rays"]) == (160, 251, 167)
    for tx, ty in [(60, 450), (385, 230), (418, 232), (325, 418), (356, 418)]:
        assert (
            los.inspect_ray(ref.mask, 60, 319, tx, ty, 725, ref)["classification"]
            == "Clear"
        )
    for tx, ty, kind in [(4, 0, 0), (46, 15, 1)]:
        ray = los.inspect_ray(ref.mask, 161, 252, tx, ty, 725, ref)
        hit = ray["elevation"]["first_hit"]
        assert hit["class_id"] == kind and hit["surface_m"] >= hit["ray_m"]
        assert ray["elevation"]["tx_m"] == pytest.approx(56.44)
        assert hit["ray_m"] == pytest.approx(
            56.44 + (ray["elevation"]["rx_m"] - 56.44) * hit["t"]
        )


def test_science_and_demo():
    assert js("health")["available"] and js("health")["model_loads"] == 1
    science = js("science")
    assert len(science["history"]) == 40
    assert science["history"][34] == {"epoch": 35, "source": "Unavailable"}
    assert science["history"][35]["source"] == "Kaggle (rounded)"
    assert sum(v["original_pairs"] for v in science["partitions"].values()) == 5472
    assert set(science["reports"]) == {"v1", "v2.1"}
    assert (
        hashlib.sha256((ASSETS / "demo.png").read_bytes()).hexdigest()
        == science["demo"]["image_sha256"]
    )


@pytest.mark.parametrize("size", [(512, 512), (301, 187), (61, 49)])
def test_live_upload_to_all_exports(size):
    with Image.open(ASSETS / "demo.png") as source:
        rgb = source.crop((0, 0, *size))
    buf = io.BytesIO()
    rgb.save(buf, "PNG")
    scene = js("scenes?filename=acceptance.png", buf.getvalue())
    path = f"scenes/{scene['id']}"
    assert np.array_equal(raster(call(path + "/original")), rgb)
    server_pid = next(
        c.pid
        for c in psutil.net_connections(kind="tcp")
        if c.status == "LISTEN" and c.laddr.port == PORT
    )
    proc = psutil.Process(server_pid)
    before = peak = proc.memory_info().rss
    js(path + "/run", b"")
    if size == (512, 512):
        with pytest.raises(urllib.error.HTTPError) as duplicate:
            call(path + "/run", b"")
        assert duplicate.value.code == 409
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        state = js(path)
        peak = max(peak, proc.memory_info().rss)
        if state["stage"] in ("complete", "error"):
            break
        time.sleep(0.05)
    assert state["stage"] == "complete", state
    result = state["result"]
    assert result["model"] == "V2.1" and result["device"] == "cpu"
    assert result["pixels"] == size[0] * size[1]
    assert result["seconds"] > 0
    assert js("health")["model_loads"] == 1
    assert state["tiles_done"] == state["tiles_total"]
    print(
        f"{size} | {state['tiles_done']} tiles | {result['seconds']:.3f} s | "
        f"server RSS {before / 2**20:.1f} -> sampled peak {peak / 2**20:.1f} MiB | "
        f"counts {[r['pixels'] for r in result['classes']]}"
    )
    artifacts = {
        k: call(path + "/exports/" + k)
        for k in ("raw", "color", "overlay", "csv", "json")
    }
    ids = raster(artifacts["raw"])
    assert ids.dtype == np.uint8 and ids.shape == (size[1], size[0])
    assert set(np.unique(ids)) <= {0, 1, 2}
    placement = js(path + "/placement/view")
    site = placement["recommendation"]
    assert "sites" not in placement
    assert js(path + "/placement/json")["seconds"] == placement["seconds"]
    if site:
        x, y = site["x"], site["y"]
        assert ids[y, x] == 0
        assert site["effective_tx_m"] == 25 and "score" not in site
        assert placement["geometry"]["method"] == "paved-barycenter"
        assert placement["geometry"]["mode"] == "assumed"
        assert placement["map"].startswith("data:image/png;base64,")
        with zipfile.ZipFile(io.BytesIO(call(path + "/placement/zip"))) as z:
            assert (
                json.loads(z.read("antenna-placement.json"))["recommendation"] == site
            )
            row = next(
                csv.DictReader(io.StringIO(z.read("antenna-placement.csv").decode()))
            )
            assert float(row["distance_px"]) == site["distance_px"]
            assert float(row["assumed_building_height_m"]) == 15
            assert not raster(z.read("rooftop-clearance.png")).any()
            for name in ("antenna-placement.png", "rooftop-clearance.png"):
                with Image.open(io.BytesIO(z.read(name))) as png:
                    assert json.loads(png.info["geometry"]) == placement["geometry"]
        params = f"?x={x}&y={y}"
        # Loading the mask and tracing the first point can overlap in the browser.
        with ThreadPoolExecutor(max_workers=1) as pool:
            preview = pool.submit(call, path + "/exports/color?download=false")
            default = js(path + "/los/json" + params)
            assert preview.result() == artifacts["color"]
        assert default["geometry"]["mode"] == "assumed"
        assert default["geometry"]["building_height"] == 15
        assert default["effective_tx_m"] == 25
        assert (
            default["geometry"]["mount"] == 10
            and default["geometry"]["receiver"] == 1.5
        )
        assert (
            js(path + "/los/json" + params + "&building_height=8")["effective_tx_m"]
            == 18
        )
        assert (
            js(path + "/los/json" + params + "&receiver=20&mount=20")["clear_fraction"]
            == 1
        )
        with pytest.raises(urllib.error.HTTPError) as error:
            call(path + "/placement/json?mount=2")
        assert error.value.code == 422
        assert js(path + "/placement/json")["recommendation"] == site
    if size == (512, 512):
        assert site and placement["suppressed_pixels"] > 0
        survey = js(path + "/heights/view")
        assert survey["estimated"] == 0 and survey["unresolved"] == 11
        assert "acquisition" not in survey and survey["direction_deg"] is None
        assert survey["buildings"] == []
        with zipfile.ZipFile(io.BytesIO(call(path + "/heights/zip"))) as z:
            assert raster(z.read("heights.png")).shape[:2] == ids.shape
            assert raster(z.read("shadows.png")).shape[:2] == ids.shape
            rows = json.loads(z.read("heights.json"))["buildings"]
            assert len(rows) == 11 and all(
                r["relative_index"] is None and r["quality"] for r in rows
            )
            np.testing.assert_array_equal(
                raster(z.read("heights.png"))[:, :, :3], np.asarray(rgb)
            )
            assert not raster(z.read("shadows.png"))[:, :, 3].any()
            assert len(z.read("heights.csv").splitlines()) == 12
        assert scene["potsdam_demo"]
        check_historical_reference(ids)
        assert call(path + "/exports/raw") == artifacts["raw"]
    elif size == (301, 187):
        check_assumed_upload(path, ids)
        assert call(path + "/exports/raw") == artifacts["raw"]
    elif size == (61, 49):
        assert site is None and placement["message"]
    assert js(path)["result"] == result
    colors = np.array(CLASS_COLORS, dtype=np.uint8)[ids]
    np.testing.assert_array_equal(raster(artifacts["color"]), colors)
    overlay = np.asarray(rgb) * 0.55 + colors * 0.45
    np.testing.assert_allclose(raster(artifacts["overlay"]), overlay, atol=1)
    np.testing.assert_array_equal(
        raster(call(path + "/exports/overlay?visible=0")), rgb
    )
    assert [s["pixels"] for s in result["classes"]] == np.bincount(
        ids.ravel(), minlength=3
    ).tolist()
    assert sum(s["percent"] for s in result["classes"]) == pytest.approx(100)
    assert json.loads(artifacts["json"])["image"] == scene
    rows = list(csv.DictReader(io.StringIO(artifacts["csv"].decode())))
    assert [int(row["pixel_count"]) for row in rows] == [
        s["pixels"] for s in result["classes"]
    ]
    with zipfile.ZipFile(io.BytesIO(call(path + "/exports/zip"))) as archive:
        assert len(archive.namelist()) == 5
        for kind, content in artifacts.items():
            ext = "png" if kind in ("raw", "color", "overlay") else kind
            assert archive.read(f"acceptance_{kind}.{ext}") == content
    for grid_size in (64, 31):
        before = proc.memory_info().rss
        grid = js(path + f"/density?size={grid_size}")
        print(
            f"grid {size} / {grid_size}: {grid['seconds']:.5f} s; server RSS after {proc.memory_info().rss / 2**20:.1f} MiB (before {before / 2**20:.1f})"
        )
        assert grid["totals"] == [r["pixels"] for r in result["classes"]]
        assert sum(grid["category_pixels"]) == ids.size
        assert grid["rows"] * grid["cols"] == len(grid["counts"])
    with zipfile.ZipFile(io.BytesIO(call(path + "/density/zip?size=31"))) as archive:
        manifest = json.loads(archive.read("analysis.json"))
        assert manifest["segmentation"] == result
        assert sum(c["pixels"] for c in manifest["cells"]) == ids.size
        for kind in (
            "weighted",
            "combined",
            "building",
            "vegetation",
            "paved",
            "overlay",
        ):
            assert raster(archive.read(kind + ".png")).shape == (*ids.shape, 3)
    tuned = js(path + "/density?size=31&wb=.8&wv=.2&wp=.1")
    assert tuned["totals"] == grid["totals"]
    assert tuned["global_weighted_percent"] == pytest.approx(
        100 * np.dot(grid["totals"], [0.8, 0.2, 0.1]) / ids.size
    )
    paved = np.argwhere(ids == 2)
    y, x = paved[np.argmin(((paved - np.array(ids.shape) // 2) ** 2).sum(axis=1))]
    params = f"?x={x}&y={y}&radius=128&step=8"
    before = peak = proc.memory_info().rss
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(js, path + "/los/view" + params)
        while not job.done():
            peak = max(peak, proc.memory_info().rss)
            time.sleep(0.005)
        analysis = job.result()
    peak = max(peak, proc.memory_info().rss)
    print(
        f"LoS {size}, observer {x},{y} · {analysis['rays']} rays, {analysis['evaluated']} pixels, {analysis['seconds']:.5f}s; server RSS {before / 2**20:.1f} -> sampled peak {peak / 2**20:.1f} MiB"
    )
    assert analysis["evaluated"] + analysis["unevaluated"] == ids.size
    assert sum(c["percent"] for c in analysis["classes"][:3]) == pytest.approx(100)
    with zipfile.ZipFile(io.BytesIO(call(path + "/los/zip" + params))) as z:
        assert json.loads(z.read("statistics.json"))["scene"] == scene["id"]
        assert raster(z.read("map.png")).shape == ids.shape
        assert raster(z.read("overlay.png")).shape == (*ids.shape, 3)
    assert js(path)["result"] == result
    assert js("health")["model_loads"] == 1
    call(path, method="DELETE")
    with pytest.raises(urllib.error.HTTPError) as gone:
        call(path)
    assert gone.value.code == 404
    with pytest.raises(urllib.error.HTTPError) as stale:
        call(path + "/los/view" + params)
    assert stale.value.code == 404


def test_rejected_inputs_leave_previous_image_available():
    image = js("demo", b"")
    valid = (ASSETS / "demo.png").read_bytes()
    big = io.BytesIO()
    Image.new("RGB", (2049, 2049)).save(big, "PNG")
    for payload, status in [(b"hello", 422), (valid[:100], 422), (big.getvalue(), 413)]:
        with pytest.raises(urllib.error.HTTPError) as error:
            call("scenes?filename=pretend.png", payload)
        assert error.value.code == status
        assert js("scenes/" + image["id"])["stage"] == "ready"
    call("scenes/" + image["id"], method="DELETE")
