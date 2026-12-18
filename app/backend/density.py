"""Grid occupancy derived exclusively from native class IDs. Bounds are half-open."""

import csv
import io
import json
import time
import zipfile
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field, model_validator

MODES = ("combined", "building", "vegetation", "paved", "weighted")
CATEGORIES = ("Low", "Moderate", "High", "Very high")
STOPS = [(39, 145, 112), (214, 219, 89), (250, 152, 55), (192, 52, 62)]
Mode = Literal["combined", "building", "vegetation", "paved", "weighted"]
Kind = Literal[
    "weighted",
    "combined",
    "building",
    "vegetation",
    "paved",
    "overlay",
    "csv",
    "json",
    "zip",
]


class Settings(BaseModel):
    size: int = Field(default=64, ge=8, le=1024)
    wb: float = 1.0
    wv: float = 0.4
    wp: float = 0.0
    low: float = 25
    mid: float = 50
    high: float = 75

    @model_validator(mode="after")
    def ascending(self):
        if not 0 <= self.wp <= self.wv <= self.wb <= 1:
            raise ValueError("Require 0 ≤ paved ≤ vegetation ≤ buildings ≤ 1.")
        if not 0 < self.low < self.mid < self.high < 100:
            raise ValueError(
                "Use three ascending thresholds strictly between 0 and 100."
            )
        return self


class Grid(BaseModel):
    """Counts are [buildings, vegetation, paved] in row-major cell order."""

    width: int
    height: int
    rows: int
    cols: int
    settings: Settings
    counts: list[tuple[int, int, int]]
    global_weighted_percent: float
    totals: list[int]
    category_cells: list[int]
    category_pixels: list[int]
    histogram: list[int]
    highest: int
    lowest: int
    seconds: float
    palette: list[tuple[int, int, int]]


def weighted_fraction(counts, weights):
    """Occupancy fraction for one count triplet or a matrix of triplets."""
    return (counts @ weights) / counts.sum(axis=-1)


def analyze(ids, settings):
    start = time.perf_counter()
    height, width = ids.shape
    size = settings.size
    ys, xs = np.arange(0, height, size), np.arange(0, width, size)
    # Sum across block starts separately in each dimension, retaining partial edges.
    counts = np.stack(
        [
            np.add.reduceat(
                np.add.reduceat(ids == k, ys, axis=0, dtype=np.int32),
                xs,
                axis=1,
                dtype=np.int32,
            ).ravel()
            for k in range(3)
        ],
        axis=1,
    )
    pixels = counts.sum(axis=1)
    if pixels.sum() != ids.size:
        raise ValueError("Unexpected class ID in reconstructed mask.")
    weights = (settings.wb, settings.wv, settings.wp)
    obstacle = 100 * weighted_fraction(counts, weights)
    categories = np.searchsorted(
        [settings.low, settings.mid, settings.high], obstacle, side="right"
    )
    grid = Grid(
        width=width,
        height=height,
        rows=len(ys),
        cols=len(xs),
        settings=settings,
        counts=counts.tolist(),
        totals=counts.sum(axis=0).tolist(),
        global_weighted_percent=100 * weighted_fraction(counts.sum(axis=0), weights),
        category_cells=np.bincount(categories, minlength=4).tolist(),
        category_pixels=np.bincount(categories, weights=pixels, minlength=4)
        .astype(int)
        .tolist(),
        histogram=np.histogram(obstacle, bins=np.linspace(0, 100, 11))[0].tolist(),
        highest=int(obstacle.argmax()),
        lowest=int(obstacle.argmin()),
        seconds=0,
        palette=STOPS,
    )
    grid.seconds = time.perf_counter() - start
    return grid


def cells(grid):
    size = grid.settings.size
    for i, counts in enumerate(grid.counts):
        row, col = divmod(i, grid.cols)
        x, y = col * size, row * size
        n = sum(counts)
        b, v, p = (100 * k / n for k in counts)
        obstacle = 100 * (counts[0] + counts[1]) / n
        weighted = grid.settings.wb * b + grid.settings.wv * v + grid.settings.wp * p
        category = sum(
            weighted >= t
            for t in (grid.settings.low, grid.settings.mid, grid.settings.high)
        )
        yield dict(
            id=f"R{row + 1}C{col + 1}",
            row=row + 1,
            column=col + 1,
            x0=x,
            y0=y,
            x1=min(x + size, grid.width),
            y1=min(y + size, grid.height),
            pixels=n,
            buildings=counts[0],
            vegetation=counts[1],
            paved=counts[2],
            building_percent=b,
            vegetation_percent=v,
            paved_percent=p,
            obstacle_percent=obstacle,
            weighted_percent=weighted,
            category=CATEGORIES[category],
        )


def heatmap(grid, mode):
    counts = np.asarray(grid.counts)
    numerator = (
        counts @ (grid.settings.wb, grid.settings.wv, grid.settings.wp)
        if mode == "weighted"
        else (
            counts[:, :2].sum(axis=1)
            if mode == "combined"
            else counts[:, MODES.index(mode) - 1]
        )
    )
    fraction = numerator / counts.sum(axis=1)
    position = fraction * (len(STOPS) - 1)
    index = np.minimum(position.astype(int), len(STOPS) - 2)
    stops = np.asarray(STOPS)
    colors = (
        stops[index] + (stops[index + 1] - stops[index]) * (position - index)[:, None]
    )
    tiles = np.floor(colors + 0.5).astype(np.uint8).reshape(grid.rows, grid.cols, 3)
    # Output coordinates are mapped to cell indices even when the last cell is partial.
    size = grid.settings.size
    return Image.fromarray(
        tiles[np.arange(grid.height)[:, None] // size, np.arange(grid.width) // size]
    )


def serialize(grid, result, original, kind, mode, opacity, grid_lines, line_opacity):
    def artifact(key):
        if key == "csv":
            rows = cells(grid)
            first = next(rows)
            buf = io.StringIO(newline="")
            writer = csv.DictWriter(buf, fieldnames=first.keys())
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(rows)
            return buf.getvalue().encode(), "csv", "text/csv"
        if key == "json":
            meta = grid.model_dump(exclude={"counts"})
            meta.update(
                schema_version=2,
                segmentation=result.model_dump(),
                bounds="zero-based [x0,x1) and [y0,y1); row and column one-based",
                definitions={
                    "building": "100 Nb/N",
                    "vegetation": "100 Nv/N",
                    "paved": "100 Np/N",
                    "weighted": "100 (wb Nb + wv Nv + wp Np)/N",
                    "combined": "100 (Nb+Nv)/N",
                },
                categories=CATEGORIES,
                overlay=dict(
                    mode=mode,
                    opacity=opacity,
                    grid=grid_lines,
                    line_opacity=line_opacity,
                ),
                cells=list(cells(grid)),
            )
            return (
                json.dumps(meta, separators=(",", ":")).encode(),
                "json",
                "application/json",
            )
        image = heatmap(grid, mode if key == "overlay" else key)
        if key == "overlay":
            with Image.open(io.BytesIO(original)) as rgb:
                image = Image.blend(rgb.convert("RGB"), image, opacity)
            if grid_lines:
                from PIL import ImageDraw

                draw = ImageDraw.Draw(image, "RGBA")
                color = (255, 255, 255, round(255 * line_opacity))
                for x in range(0, grid.width, grid.settings.size):
                    draw.line((x, 0, x, grid.height - 1), fill=color)
                for y in range(0, grid.height, grid.settings.size):
                    draw.line((0, y, grid.width - 1, y), fill=color)
        stream = io.BytesIO()
        image.save(stream, "PNG")
        return stream.getvalue(), "png", "image/png"

    if kind != "zip":
        return artifact(kind)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for key in (*MODES, "overlay", "csv", "json"):
            content, ext, _ = artifact(key)
            stem = {"csv": "grid-statistics", "json": "analysis"}.get(key, key)
            archive.writestr(f"{stem}.{ext}", content)
    return out.getvalue(), "zip", "application/zip"
