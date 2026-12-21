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
    positions = []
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
        with zipfile.ZipFile(
            io.BytesIO(call(path + "/placement/zip?" + settings))
        ) as z:
            meta = json.loads(z.read("antenna-placement.json"))
            assert meta["geometry"] == geometry
            site = meta["recommendation"]
            x, y = site["x"], site["y"]
            positions.append((x, y))
            row = next(
                csv.DictReader(io.StringIO(z.read("antenna-placement.csv").decode()))
            )
            assert row["elevation_basis"] == "assumed"
            assert float(row["mount_m"]) == mount
            assert float(row["assumed_building_height_m"]) == 12
            binary = z.read("rooftop-los.png")
            assert binary == call(path + f"/los/map?{settings}&x={x}&y={y}")
            for name in ("antenna-placement.png", "rooftop-los.png"):
                with Image.open(io.BytesIO(z.read(name))) as png:
                    assert json.loads(png.info["geometry"]) == geometry
    assert positions[1] != positions[0] and positions[2] != positions[0]
    # Returning to 2D must clear all metric information.
    flat = js(path + f"/los/ray?{observer}&tx=11&ty=13&mode=2d")
    assert flat["elevation"] is None and flat["geometry"]["mode"] == "2d"
    invalid = [
        f"{field}={value}"
        for field in ("mount", "receiver", "building_height")
        for value in ("", "abc", "-1", "0", "1001", "nan", "inf", "-inf")
    ]
    for endpoint in ("/placement/json?", f"/los/json?{observer}&"):
        for bad in [*invalid, "mode=2d&building_height=12"]:
            with pytest.raises(urllib.error.HTTPError) as error:
                call(path + endpoint + bad)
            assert error.value.code == 422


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
        assert site["score"] == pytest.approx(
            100
            * (
                0.75
                * site["clear_rays"]
                / (site["total_rays"] - site["unassessed_rays"])
                + 0.25 * (1 - placement["density_fraction"])
            )
        )
        assert placement["map"].startswith("data:image/png;base64,")
        print(
            f"Rooftop ({x}, {y}), {site['total_rays']} rays, {placement['seconds']:.3f} s"
        )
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
        flat = js(path + "/placement/json?mode=2d")
        assert flat["geometry"]["mode"] == "2d"
        assert flat["suppressed_pixels"] <= placement["suppressed_pixels"]
        if scene["reference_available"]:
            assert placement["geometry"]["source"] == "reference"
            assert placement["geometry"]["elevation_basis"] == "measured"
            with pytest.raises(urllib.error.HTTPError) as error:
                call(path + "/placement/json?mode=assumed&building_height=12")
            assert error.value.code == 422
            assert placement["comparison_2d"] == flat["recommendation"]
            assert site["unassessed_rays"] == 0
            assert site["clear_rays"] + site["obstructed_rays"] == site["total_rays"]
            assert (x, y) == (161, 252)
            assert (
                placement["geometry"]["mount"] == 10
                and placement["geometry"]["receiver"] == 1.5
            )
            previous = js(path + "/placement/json?mount=2")["recommendation"]
            assert (previous["x"], previous["y"], previous["clear_rays"]) == (
                160,
                251,
                167,
            )
            assert site["clear_rays"] == 171
            with zipfile.ZipFile(io.BytesIO(call(path + "/placement/zip"))) as exported:
                binary = raster(exported.read("rooftop-los.png"))
                assert set(np.unique(binary)) == {0, 2, 3}
                standalone = raster(call(path + f"/los/map?x={x}&y={y}"))
                np.testing.assert_array_equal(binary, standalone)
                row = next(
                    csv.DictReader(
                        io.StringIO(exported.read("antenna-placement.csv").decode())
                    )
                )
                assert int(row["clear_rays"]) == site["clear_rays"]
                assert row["elevation_basis"] == "measured"
                assert (
                    json.loads(exported.read("antenna-placement.json"))[
                        "recommendation"
                    ]
                    == site
                )
            assert site["total_rays"] == flat["recommendation"]["total_rays"]
            # Old eave/re-entry and car hits are now clear in both viewers.
            for tx, ty in [(60, 450), (385, 230), (418, 232), (325, 418), (356, 418)]:
                ray = js(
                    path + f"/los/ray?mode=height&x=60&y=319&tx={tx}&ty={ty}&radius=725"
                )
                assert ray["classification"] == "Clear", ray["elevation"]
            for tx, ty, kind in [(4, 0, 0), (46, 15, 1)]:
                ray = js(
                    path
                    + f"/los/ray?mode=height&x={x}&y={y}&tx={tx}&ty={ty}&radius=725"
                )
                hit = ray["elevation"]["first_hit"]
                assert binary[ty, tx] == 2 and hit["class_id"] == kind
                assert hit["surface_m"] >= hit["ray_m"]
                assert ray["elevation"]["tx_m"] == pytest.approx(56.44)
                assert hit["ray_m"] == pytest.approx(
                    56.44 + (ray["elevation"]["rx_m"] - 56.44) * hit["t"]
                )
        else:
            assert placement["geometry"]["mode"] == "assumed"
            assert placement["comparison_2d"] == flat["recommendation"]
        with pytest.raises(urllib.error.HTTPError) as removed:
            call(path + "/placement/json?mode=scenario&building=10")
        assert removed.value.code == 422
        assert np.all(ids[y - 8 : y + 9, x - 8 : x + 9] == 0)
        assert call(path + "/exports/raw") == artifacts["raw"]
    elif size == (301, 187):
        assert placement["geometry"]["mode"] == "assumed"
        assert placement["geometry"]["building_height"] == 10
        assert placement["geometry"]["mount"] == 10
        assert placement["geometry"]["receiver"] == 1.5
        assert js(path + "/los/json?x=176&y=51")["geometry"] == placement["geometry"]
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
