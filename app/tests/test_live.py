"""Acceptance against a running local Studio; uses bundled public RGB only."""

import csv
import hashlib
import io
import json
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

URL = "http://127.0.0.1:8766/api/"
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
        if c.status == "LISTEN" and c.laddr.port == 8766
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
