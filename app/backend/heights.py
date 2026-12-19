"""Relative image-space shadows and independent reference elevation geometry."""

import base64
import csv
import io
import json
import math
import zipfile
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

from app.backend import elevation, los, placement


def shadow_mask(rgb, mask):
    # Otsu split on open ground only. Require contrast against the bright population.
    lum = np.asarray(Image.fromarray(rgb).convert("L"))
    hist = np.bincount(lum[mask == 2], minlength=256).astype(float)
    total = hist.sum()
    if total < 16:
        return np.zeros_like(mask, bool)
    weight = hist.cumsum()
    moment = (hist * np.arange(256)).cumsum()
    valid = (weight >= 6) & (total - weight >= 6)
    contrast = (moment[-1] - moment) / np.maximum(
        1, total - weight
    ) - moment / np.maximum(1, weight)
    variance = np.where(valid, weight * (total - weight) * contrast**2, 0)
    split = int(variance.argmax())
    if not valid[split] or contrast[split] < 24:
        return np.zeros_like(mask, bool)
    bright = (moment[-1] - moment[split]) / (total - weight[split])
    # The upper quartile limits bias from isolated specular highlights.
    typical = int(np.searchsorted(weight, total * 0.75))
    _, sat, value = np.asarray(Image.fromarray(rgb).convert("HSV")).transpose(2, 0, 1)
    ground = mask == 2
    candidate = ground & (lum <= min(split, 0.72 * bright, 0.7 * typical))
    candidate &= (sat < 125) & (value <= 0.85 * bright)
    opened = ndimage.binary_opening(candidate, placement.CONNECTED)
    closed = ndimage.binary_closing(opened, placement.CONNECTED)
    # Permit weak penumbra pixels in a narrow gap, never a bright separator.
    return opened | (closed & ground & (lum < 0.8 * bright) & (sat < 125))


def measure(mask, labels, shadow, rows):
    # Only connected dark regions with a unique adjacent roof and visible endpoint.
    dark, n = ndimage.label(shadow, structure=placement.CONNECTED)
    if not n or not rows:
        return
    edges = np.unique(np.concatenate([dark[0], dark[-1], dark[:, 0], dark[:, -1]]))
    unsafe = np.zeros(n + 1, bool)
    unsafe[edges] = True
    largest = ndimage.maximum_filter(labels, 3)
    smallest = ndimage.minimum_filter(np.where(labels, labels, len(rows) + 1), 3)
    low = np.full(n + 1, len(rows) + 1, np.int32)
    high = np.zeros(n + 1, np.int32)
    np.minimum.at(low, dark[shadow], smallest[shadow])
    np.maximum.at(high, dark[shadow], largest[shadow])
    unsafe |= low != high
    # Each isolated shadow votes once. Its displacement from the contact
    # edge provides a bearing in image coordinates, independent of roof size.
    sizes = np.bincount(dark.ravel(), minlength=n + 1)
    contact = shadow & (largest > 0)
    touches = np.bincount(dark[contact], minlength=n + 1)
    fragments = np.bincount(high[(touches > 0) & (sizes >= 9)], minlength=len(rows) + 1)
    candidates = np.flatnonzero(
        ~unsafe & (touches >= 5) & (sizes >= 20) & (fragments[high] == 1)
    )
    if len(candidates) < 2:
        return
    cy, cx = np.nonzero(contact)
    sy, sx = np.nonzero(shadow)

    def centers(y, x):
        ids = dark[y, x]
        return (
            np.column_stack(
                [
                    np.bincount(ids, weights=v, minlength=n + 1)[candidates]
                    for v in (x, y)
                ]
            )
            / np.bincount(ids, minlength=n + 1)[candidates, None]
        )

    delta = centers(sy, sx) - centers(cy, cx)
    length = np.linalg.norm(delta, axis=1)
    # Reject short dark flecks and long thin strips extending along a road.
    good = (length >= 1) & (length < 3 * touches[candidates])
    candidates = candidates[good]
    unit_vectors = delta[good] / length[good, None]
    if len(candidates) < 2:
        return
    mean = unit_vectors.mean(axis=0)
    if np.linalg.norm(mean) < 0.6:
        return
    aligned = unit_vectors @ (mean / np.linalg.norm(mean)) >= math.cos(math.radians(20))
    if aligned.sum() < max(2, 0.65 * len(candidates)):
        return
    direction = unit_vectors[aligned].mean(axis=0)
    dx, dy = direction / np.linalg.norm(direction)
    eligible = np.zeros(n + 1, bool)
    eligible[candidates[aligned]] = True
    unsafe |= ~eligible
    unit = max(abs(dx), abs(dy))
    dx, dy = dx / unit, dy / unit
    # Start at sun-opposed roof boundaries. One dominant-axis step per sample.
    sy, sx = round(dy), round(dx)
    h, w = mask.shape
    shifted = ndimage.shift(labels, (sy, sx), order=0, cval=0, prefilter=False)
    yy, xx = np.nonzero(shadow & (shifted > 0))
    owners = shifted[yy, xx]
    order = owners.argsort(kind="stable")
    offsets = np.bincount(owners, minlength=len(rows) + 1).cumsum()
    budget = 4_000_000
    for row in rows:
        i = row["id"]
        indices = order[offsets[i - 1] : offsets[i]]
        if not len(indices):
            continue
        shadow_ids = np.unique(dark[yy[indices], xx[indices]])
        if len(shadow_ids) != 1 or unsafe[shadow_ids[0]]:
            row["quality"] = "Clipped, overlapping or fragmented shadow"
            continue
        lengths = []
        if len(indices) > 96:
            indices = indices[np.linspace(0, len(indices) - 1, 96, dtype=int)]
        for k in indices:
            x0, y0 = int(xx[k]) - sx, int(yy[k]) - sy
            run = 0
            for j in range(1, max(h, w) + 1):
                budget -= 1
                if budget < 0:
                    break
                x, y = x0 + round(dx * j), y0 + round(dy * j)
                if not (0 <= x < w and 0 <= y < h and mask[y, x] == 2):
                    break
                if dark[y, x] == shadow_ids[0]:
                    if j != run + 1:
                        break
                    run += 1
                elif j == run + 2:
                    if run >= 3:
                        lengths.append(run / unit)
                    break
            if budget < 0:
                break
        if len(lengths) < max(5, len(indices) * 0.6):
            row["quality"] = "Insufficient complete profiles"
            continue
        median = float(np.median(lengths))
        inliers = [v for v in lengths if abs(v - median) <= max(1, median * 0.2)]
        if len(inliers) < max(5, 0.75 * len(lengths)):
            row["quality"] = "Inconsistent shadow lengths"
            continue
        length = float(np.median(inliers))
        row.update(
            length_px=length,
            shadow_id=int(shadow_ids[0]),
            profiles=len(inliers),
            quality="Strong agreement"
            if len(inliers) >= 12 and len(inliers) >= 0.9 * len(indices)
            else "Moderate agreement",
        )

    accepted = [row for row in rows if row["length_px"] is not None]
    if len(accepted) < 2:
        for row in accepted:
            row.update(
                length_px=None, profiles=0, quality="Insufficient independent shadows"
            )
        return
    longest = max(row["length_px"] for row in accepted)
    for row in accepted:
        row["relative_index"] = 100 * row["length_px"] / longest
    return math.degrees(math.atan2(dy, dx)) % 360


@dataclass
class Survey:
    mask: np.ndarray
    labels: np.ndarray
    shadow: np.ndarray
    rows: list
    direction: float | None

    def summary(self):
        lengths = [r["length_px"] for r in self.rows if r["length_px"] is not None]
        return dict(
            method="studio-paved-otsu-roof-profiles",
            estimated=len(lengths),
            unresolved=len(self.rows) - len(lengths),
            maximum_px=max(lengths, default=None),
            direction_deg=self.direction,
            direction_convention="Clockwise from image right",
            relative_index_definition="100 × shadow length / longest accepted shadow in this image",
            limitation="Relative proxy under common illumination on approximately flat terrain. No metric conversion.",
        )


def analyze(rgb, ids):
    mask, _, _ = placement.prepare_roofs(ids)
    scale = max(0.5, math.sqrt(ids.size) / 512)
    labels, areas, sections = placement.components(mask == 0, 20 * scale**2)
    shadow = shadow_mask(rgb, ids)
    rows = []
    for i, (area, section) in enumerate(zip(areas, sections, strict=True), 1):
        ys, xs = section
        rows.append(
            dict(
                id=i,
                area_px=int(area),
                relative_index=None,
                length_px=None,
                profiles=0,
                quality="No consistent attached shadow",
                bounds=[xs.start, ys.start, xs.stop, ys.stop],
            )
        )
    direction = measure(mask, labels, shadow, rows)
    accepted = [
        row.pop("shadow_id", 0) for row in rows if row["relative_index"] is not None
    ]
    for row in rows:
        row.pop("shadow_id", None)
    dark, _ = ndimage.label(shadow, structure=placement.CONNECTED)
    return Survey(mask, labels, np.isin(dark, accepted), rows, direction)


def encode(image):
    return "data:image/png;base64," + base64.b64encode(los.png(image)).decode("ascii")


def layers(survey):
    # Scene-relative index bands, transparent for unresolved roofs. Alpha preserves the RGB context.
    palette = np.array(
        [
            [0, 0, 0, 0],
            [47, 192, 193, 210],
            [63, 134, 238, 210],
            [161, 120, 242, 210],
            [244, 163, 70, 210],
        ],
        np.uint8,
    )
    bands = [0] + [
        0
        if row["relative_index"] is None
        else 1 + int(np.searchsorted([25, 50, 75], row["relative_index"], side="right"))
        for row in survey.rows
    ]
    heights = Image.fromarray(palette[np.asarray(bands)[survey.labels]])
    shadows = Image.fromarray(
        np.array([[0, 0, 0, 0], [253, 207, 77, 155]], np.uint8)[
            survey.shadow.view(np.uint8)
        ]
    )
    return heights, shadows


def deliver(survey, original, kind, source):
    meta = dict(
        **source,
        **survey.summary(),
        buildings=survey.rows,
    )
    if kind == "json":
        return json.dumps(meta, indent=2).encode(), "application/json"
    if kind == "csv":
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(
            buf,
            fieldnames=[
                "id",
                "area_px",
                "relative_index",
                "length_px",
                "profiles",
                "quality",
                "bounds",
            ],
        )
        writer.writeheader()
        writer.writerows(survey.rows)
        return buf.getvalue().encode(), "text/csv"
    roofs, shadows = layers(survey)
    if kind == "view":
        # Public inspection uses stable source IDs, which need not be consecutive.
        # Audit exports above still include every rejected association.
        meta["buildings"] = [
            row for row in survey.rows if row["relative_index"] is not None
        ]
        return dict(**meta, roofs=encode(roofs), shadows=encode(shadows))
    with Image.open(io.BytesIO(original)) as rgb:
        image = Image.alpha_composite(
            Image.alpha_composite(rgb.convert("RGBA"), shadows), roofs
        )
    if kind == "png":
        return los.png(image), "image/png"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("heights.png", los.png(image))
        archive.writestr("shadows.png", los.png(shadows))
        for key in ("json", "csv"):
            archive.writestr(
                "heights." + key, deliver(survey, original, key, source)[0]
            )
    return buf.getvalue(), "application/zip"


class Geometry:
    """AGL heights for endpoint classes, common-datum surfaces for intersections."""

    def __init__(self, mask, reference, mount=10.0, receiver=1.5, *, original=None):
        self.mask = (
            placement.obstruction_mask(original, mask, reference[1])
            if original is not None
            else mask
        )
        self.gsd = 0.05 if original is not None else None
        surface, values = reference
        terrain = surface - values
        if self.gsd:
            local = ndimage.median_filter(terrain, size=21)
            terrain = np.where(np.abs(terrain - local) > 0.5, local, terrain)
        self.ground = memoryview(terrain)
        self.surface = memoryview(surface)
        self.z = memoryview(values)
        self.mount = mount
        self.receiver = receiver
        self.settings = dict(
            mode="height",
            mount=mount,
            receiver=receiver,
            source="reference",
            terrain="DSM minus nDSM with local terrain outlier rejection",
            reference=elevation.SOURCE,
            crop=elevation.BOX,
            gsd=self.gsd,
            sha256=elevation.DIGEST,
        )

    def ground_m(self, x, y):
        return self.ground[y, x]
