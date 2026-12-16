import csv
import io
import json
import zipfile
from threading import Event, Thread
from types import SimpleNamespace

import numpy as np
import psutil
import pytest
from PIL import Image
from pydantic import ValidationError

from app.backend.density import (
    MODES,
    STOPS,
    Settings,
    analyze,
    cells,
    heatmap,
    serialize,
)
from app.backend.science import science
from segmentation.optimized import lr_fraction


@pytest.mark.parametrize("label", range(3))
def test_uniform_cells(label):
    ids = np.full((7, 13), label, np.uint8)
    g = analyze(ids, Settings())
    assert g.rows == g.cols == 1 and g.totals[label] == 91
    expected = 100 if label < 2 else 0
    c = next(cells(g))
    assert c["obstacle_percent"] == expected
    assert np.all(np.asarray(heatmap(g, "combined")) == STOPS[-1 if expected else 0])


def test_true_edges_and_weighting():
    ids = np.full((11, 19), 2, dtype=np.uint8)
    ids[:8, :8] = 0
    ids[8:, 16:] = 1
    g = analyze(ids, Settings(size=8))
    covered = np.zeros(ids.shape, dtype=np.uint8)
    for c in cells(g):
        sl = np.s_[c["y0"] : c["y1"], c["x0"] : c["x1"]]
        covered[sl] += 1
        counts = np.bincount(ids[sl].ravel(), minlength=3)
        assert [c["buildings"], c["vegetation"], c["paved"]] == counts.tolist()
        assert counts.sum() == c["pixels"]
        assert c["building_percent"] + c["vegetation_percent"] + c[
            "paved_percent"
        ] == pytest.approx(100)
        assert c["obstacle_percent"] == pytest.approx(
            c["building_percent"] + c["vegetation_percent"]
        )
    assert np.all(covered == 1)
    assert (g.rows, g.cols) == (2, 3)
    assert list(cells(g))[-1]["pixels"] == 9
    assert g.category_pixels == [136, 9, 0, 64]
    assert g.totals == [64, 9, 136]
    assert sum(g.histogram) == 6 and sum(g.category_cells) == 6
    for mode in MODES:
        img = heatmap(g, mode)
        assert img.size == (19, 11)
        if mode == "weighted":
            assert img.getpixel((18, 10)) == (221, 206, 82)
            continue
        assert img.getpixel((18, 10)) == tuple(
            STOPS[-1 if mode in ("vegetation", "combined") else 0]
        )


@pytest.mark.parametrize(
    "bad",
    [
        {"size": 0},
        {"size": 7},
        {"size": 1025},
        {"size": 8.5},
        {"low": 0},
        {"mid": 25},
        {"mid": 80},
        {"high": 100},
        {"mid": float("nan")},
    ],
)
def test_invalid_settings(bad):
    with pytest.raises(ValidationError):
        Settings(**bad)


def test_threshold_edges_and_exports():
    ids = np.full((8, 40), 2, np.uint8)
    for i in range(5):
        ids[: 2 * i, 8 * i : 8 * (i + 1)] = 0
    g = analyze(ids, Settings(size=8))
    assert [c["category"] for c in cells(g)] == [
        "Low",
        "Moderate",
        "High",
        "Very high",
        "Very high",
    ]
    # Half obstacle coverage lies halfway between the yellow and orange stops.
    assert heatmap(g, "combined").getpixel((16, 0)) == (232, 186, 72)
    assert g.histogram[-1] == 1
    original = io.BytesIO()
    Image.new("RGB", (40, 8), (12, 34, 56)).save(original, "PNG")
    result = SimpleNamespace(model_dump=lambda: dict(model="V2.1"))
    payload, ext, _ = serialize(
        g, result, original.getvalue(), "zip", "building", 0, False, 0
    )
    assert ext == "zip"
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        assert len(z.namelist()) == 8
        for key in (*MODES, "overlay"):
            im = Image.open(io.BytesIO(z.read(key + ".png")))
            assert im.size == (40, 8)
            if key == "overlay":
                assert im.getpixel((0, 0)) == (12, 34, 56)
        meta = json.loads(z.read("analysis.json"))
        assert meta["cells"] == list(cells(g))
        assert (
            len(
                list(
                    csv.DictReader(io.StringIO(z.read("grid-statistics.csv").decode()))
                )
            )
            == 5
        )


def test_image_limit_grid_performance():
    ids = np.resize(np.array([0, 1, 2], np.uint8), (512, 8192))
    proc = psutil.Process()
    before = proc.memory_info().rss
    readings = [before]
    done = Event()

    def sample():
        while not done.wait(0.01):
            readings.append(proc.memory_info().rss)

    sampler = Thread(target=sample)
    sampler.start()
    try:
        g = analyze(ids, Settings(size=8))
    finally:
        readings.append(proc.memory_info().rss)
        done.set()
        sampler.join()
    print(
        f"limit grid: {len(g.counts)} cells; {g.seconds:.4f}s; RSS {before / 2**20:.1f} to {max(readings) / 2**20:.1f} MiB"
    )
    assert len(g.counts) == 65536 and sum(g.totals) == 4194304


def test_scientific_sources_and_scheduler():
    d = science()
    peaks = [*d.recipe["encoder_peak_rates"], d.recipe["learning_rate"]]
    keys = [f"encoder_{i}_decay" for i in range(1, 6)] + ["decoder_head_decay"]
    assert len(d.learning_rates) == d.epochs == 40
    for r in d.learning_rates:
        assert [r[k] for k in keys] == pytest.approx(
            [p * lr_fraction(r["epoch"] - 1, d.recipe) for p in peaks],
            rel=1e-10,
            abs=1e-16,
        )
        assert r["source"] == ("Recorded" if r["epoch"] <= 34 else "Scheduled")
    assert (
        not d.history[34].get("val_miou")
        and d.history[35]["source"] == "Kaggle (rounded)"
    )
    assert d.baseline["sha256"] == d.reports["v1"]["checkpoint_sha256"]
    assert "v2" not in d.reports
    assert d.reports["v2.1"]["miou"] * 100 == pytest.approx(80.8332, abs=0.00005)
    assert d.reports["v2.1"]["epoch"] == 23
