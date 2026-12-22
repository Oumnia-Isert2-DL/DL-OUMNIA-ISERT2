"""Automatic rooftop placement and historical visibility-based evaluation."""

import base64
import csv
import io
import json
import math
import time
import zipfile

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from app.backend import density, los
from app.backend.visibility import (
    BLOCKED,
    CLEAR,
    UNASSESSED,
    AssumedGeometry,
    Visibility,
    elevation_columns,
    method,
)

WEIGHTS = (1.0, 0.4, 0.0)
CONNECTED = np.ones((3, 3), bool)
MAX_VISITS = 24_000_000
FIELDS = (
    "x",
    "y",
    "clear_rays",
    "obstructed_rays",
    "obstructed_fraction",
    "unassessed_rays",
    "total_rays",
    "assessed_rays",
    "los_fraction",
    "density_fraction",
    "score",
)


def suitability(clear_fraction, weighted_density):
    return 100 * (0.75 * clear_fraction + 0.25 * (1 - weighted_density))


def components(binary, minimum):
    """Drop tiny labels before allocating Python slices for the surviving regions."""
    labels, count = ndimage.label(binary, structure=CONNECTED)
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    keep = areas >= minimum
    keep[0] = False
    compact = np.zeros(count + 1, np.int32)
    compact[keep] = np.arange(1, np.count_nonzero(keep) + 1)
    labels = compact[labels]
    return labels, areas[keep], ndimage.find_objects(labels)


def suspected_transient(ids, labels, section, label, region, depth, scale):
    """Conservative shape and context check, independent of roof eligibility."""
    rows, cols = section
    h, w = ids.shape
    if (
        rows.start == 0
        or cols.start == 0
        or rows.stop == h
        or cols.stop == w
        or max(region.shape) > 48 * scale
        or region.mean() < 0.32
        or not 2 * scale <= depth <= 10 * scale
    ):
        return False
    # Principal axes allow for rotated objects. Exclude square and very thin shapes.
    minor, major = np.linalg.eigvalsh(np.cov(np.nonzero(region)))
    if minor <= 0 or not 1.3**2 <= major / minor <= 3.5**2:
        return False
    pad = math.ceil(6 * scale)
    window = np.s_[
        max(0, rows.start - pad) : rows.stop + pad,
        max(0, cols.start - pad) : cols.stop + pad,
    ]
    context = ids[window][labels[window] != label]
    return (context == 2).mean() >= 0.8 and (context == 0).mean() <= 0.05


def roof_regions(ids):
    """Return an independent analysis mask, eligible roof cores and interior depths."""
    scale = max(0.5, math.sqrt(ids.size) / 512)
    mask = ids.copy()
    buildings = ids == 0
    # Padding prevents truncated image boundaries from looking like deep interiors.
    depth = ndimage.distance_transform_edt(np.pad(buildings, 1))[1:-1, 1:-1]
    labels, areas, sections = components(buildings, 20 * scale**2)
    eligible = np.zeros_like(buildings)
    for label, (area, section) in enumerate(zip(areas, sections, strict=True), 1):
        if area > 950 * scale**2 and area < 1200 * scale**2:
            continue
        region = labels[section] == label
        distance = depth[section]
        peak = distance[region].max()
        if area <= 950 * scale**2:
            if suspected_transient(ids, labels, section, label, region, peak, scale):
                mask[section][region] = 2
        elif area >= 1200 * scale**2 and peak >= 11 * scale:
            clearance = max(9 * scale, 0.38 * peak)
            eligible[section] |= region & (distance >= clearance)
    # Label cores separately so a thin bridge never hides a second usable roof.
    cores, _, _ = components(eligible, 48 * scale**2)
    return mask, cores, depth


def prepare_roofs(ids):
    mask, cores, depth = roof_regions(ids)
    sections = ndimage.find_objects(cores)
    seeds = []
    for label, section in enumerate(sections, 1):
        interior = np.where(cores[section] == label, depth[section], 0)
        y, x = divmod(int(interior.argmax()), interior.shape[1])
        seeds.append((section[1].start + x, section[0].start + y))
    return mask, cores, seeds


def grid_step(h, w, limit):
    """Smallest square cell width satisfying the budget, including partial cells."""
    low, high = 1, max(h, w)
    while low < high:
        step = (low + high) // 2
        if math.ceil(h / step) * math.ceil(w / step) <= limit:
            high = step
        else:
            low = step + 1
    return low


def grid_points(mask, step):
    """One eligible point nearest the center of each occupied cell."""
    h, w = mask.shape
    points = []
    for top in range(0, h, step):
        for left in range(0, w, step):
            block = mask[top : top + step, left : left + step]
            rows, cols = block.shape
            cy, cx = (rows - 1) // 2, (cols - 1) // 2
            if not block[cy, cx]:
                if not block.any():
                    continue
                dy, dx = np.ogrid[:rows, :cols]
                distance = (2 * dy - rows + 1) ** 2 + (2 * dx - cols + 1) ** 2
                distance[~block] = np.iinfo(distance.dtype).max
                cy, cx = divmod(int(distance.argmin()), cols)
            points.append((left + cx, top + cy))
    return points


def obstruction_mask(ids, filtered, reference_agl=None):
    """Suppress the whole road object when its prediction straddles two classes."""
    mask = filtered.copy()
    labels, areas, sections = components(ids != 2, 2)
    scale = max(0.5, math.sqrt(ids.size) / 512)
    for i, section in enumerate(sections, 1):
        ys, xs = section
        if max(ys.stop - ys.start, xs.stop - xs.start) > 120 * scale:
            continue
        region = labels[section] == i
        kinds = ids[section][region]
        if not np.any(kinds == 0):
            continue
        # A previously suppressed vehicle can also have vegetation fragments.
        suspect = np.any(filtered[section][region] == 2)
        if not suspect and reference_agl is not None and np.any(kinds == 1):
            # Only the metric 5 cm reference supports this footprint check.
            area = int(region.sum())
            if not 100 <= area <= 4800 or region.mean() < 0.25:
                continue
            minor, major = np.linalg.eigvalsh(np.cov(np.nonzero(region)))
            halo = ids[
                max(0, ys.start - 8) : ys.stop + 8, max(0, xs.start - 8) : xs.stop + 8
            ]
            q1, median, q3 = np.percentile(reference_agl[section][region], [25, 50, 75])
            suspect = (
                minor > 0
                and major / minor <= 4.5**2
                and (
                    major / minor >= 1.2**2
                    or (median <= 1.5 and (halo == 2).mean() >= 0.7)
                )
                and (halo == 2).mean() >= 0.5
                and median <= 3.5
                and q3 - q1 <= 1.0
            )
        if suspect:
            mask[section][region] = 2
    if reference_agl is not None and np.any(mask != ids):
        # Small detached pieces of the same vehicle can have vegetation IDs.
        # Require proximity, pavement context and a low median surface together.
        nearby = ndimage.distance_transform_edt(mask == ids) <= 10  # 0.5 m
        for i in np.unique(labels[nearby & (mask == 1)]):
            if not i or areas[i - 1] > 400:
                continue
            ys, xs = section = sections[i - 1]
            region = labels[section] == i
            halo = ids[
                max(0, ys.start - 8) : ys.stop + 8, max(0, xs.start - 8) : xs.stop + 8
            ]
            if (halo == 2).mean() >= 0.7 and np.median(
                reference_agl[section][region]
            ) <= 1.5:
                mask[section][region] = 2
    return mask


def find_best(mask, cores, seeds, geometry=None, *, engine=None):
    engine = engine or Visibility(mask, geometry)
    h, w = mask.shape
    stride = grid_step(h, w, 49)
    coarse = set(seeds) | set(grid_points(cores > 0, stride))
    # One refinement per core followed by three passes around the global leader.
    max_sites = len(coarse) + 8 * (len(seeds) + 3)
    ray_bound = w + h + min(w, h)
    limit = max(1, min(1024, MAX_VISITS // (max_sites * ray_bound)))
    step = grid_step(h, w, limit)
    targets = grid_points(mask != 0, step)
    if not targets:
        return None, targets, step
    seen = set()
    leaders = {}

    def evaluate(x, y):
        if (x, y) in seen or not (0 <= x < w and 0 <= y < h):
            return
        label = cores[y, x]
        if not label:
            return
        seen.add((x, y))
        outcomes = [engine.ray(x, y, tx, ty) for tx, ty in targets]
        assessed = len(targets) - outcomes.count(UNASSESSED)
        if not assessed:
            return
        clear = outcomes.count(CLEAR)
        # Rank by the same clear fraction used for scoring. Prefer better
        # support in an exact tie, then deterministic row and column order.
        key = (-clear / assessed, -assessed, y, x)
        if label not in leaders or key < leaders[label]:
            leaders[label] = key

    def refine(leader, offset):
        _, _, y, x = leader
        for dy in (-offset, 0, offset):
            for dx in (-offset, 0, offset):
                evaluate(x + dx, y + dy)

    for x, y in coarse:
        evaluate(x, y)
    if not leaders:
        return None, targets, step
    for leader in list(leaders.values()):
        refine(leader, max(1, stride // 4))
    for offset in (max(1, stride // 8), max(1, stride // 16), 1):
        refine(min(leaders.values()), offset)
    return min(leaders.values()), targets, step


def visibility_map(engine, site):
    x, y = site["x"], site["y"]
    radius = math.ceil(math.hypot(*engine.mask.shape))
    samples = engine.image(x, y, radius, outdoor=True)
    out = engine.display(samples, x, y, radius, outdoor=True)
    return "data:image/png;base64," + base64.b64encode(
        los.png(los.render(out), method(engine.geometry))
    ).decode("ascii")


def validate_mask(ids):
    if (
        not isinstance(ids, np.ndarray)
        or ids.ndim != 2
        or not ids.size
        or not np.issubdtype(ids.dtype, np.integer)
        or ids.min() < 0
        or ids.max() > 2
    ):
        raise ValueError("Expected a nonempty native 2D mask with class IDs 0, 1, 2.")


def nearest_roof(eligible, depth, paved):
    """Minimize squared distance over all eligible pixels, with exact integer ties."""
    h, w = paved.shape
    count = int(paved.sum())
    if count:
        sx = int(paved.sum(axis=0) @ np.arange(w, dtype=np.int64))
        sy = int(paved.sum(axis=1) @ np.arange(h, dtype=np.int64))
        divisor = count
    else:
        sx, sy, divisor = w - 1, h - 1, 2
    cx, cy = sx / divisor, sy / divisor
    best = None
    # Drop the constant term of divisor * J. Row-wise evaluation bounds memory
    # even for a single roof occupying the entire image.
    for y in np.flatnonzero(eligible.any(axis=1)):
        x = np.flatnonzero(eligible[y])
        costs = divisor * (x * x + y * y) - 2 * (sx * x + sy * y)
        lowest = costs.min()
        for col in x[costs == lowest]:
            key = (lowest, -depth[y, col], int(y), int(col))
            if best is None or key < best:
                best = key
    if best is None:
        return None
    _, neg_depth, y, x = best
    return dict(
        x=x,
        y=y,
        center_x=cx,
        center_y=cy,
        center_source="paved_barycenter" if count else "image_center",
        paved_pixels=count,
        distance_px=math.hypot(x - cx, y - cy),
        roof_clearance_px=float(-neg_depth),
    )


DISTANCE_MARGIN_PERCENT = 5


def planning_zone(surface, tx_m, x, y):
    """Screen native pixels by clearance and distance from the selected antenna."""
    h, w = surface.shape
    rows, cols = np.ogrid[:h, :w]
    distance_sq = (cols - x) ** 2 + (rows - y) ** 2
    valid = np.isfinite(surface)
    farthest_sq = int(distance_sq.max(where=valid, initial=0))
    keep = 100 - DISTANCE_MARGIN_PERCENT
    # Exact integer comparison includes pixels on the 95% boundary.
    within = distance_sq * 100**2 <= farthest_sq * keep**2
    result = np.full(surface.shape, UNASSESSED, dtype=np.uint8)
    result[valid] = BLOCKED
    result[valid & within & (surface < tx_m)] = CLEAR
    maximum = math.sqrt(farthest_sq)
    return result, dict(
        distance_margin_pct=DISTANCE_MARGIN_PERCENT,
        d_max_px=maximum,
        effective_radius_px=maximum * keep / 100,
    )


def automatic(ids):
    """Fixed 15 m roofs and 10 m mount. Only the LoS viewer accepts edits."""
    start = time.perf_counter()
    validate_mask(ids)
    filtered, cores, depth = roof_regions(ids)
    mask = obstruction_mask(ids, filtered)
    # Suppression can remove obstacles, but cannot add artificial service demand.
    site = nearest_roof((cores > 0) & (mask == 0), depth, ids == 2)
    scenario = AssumedGeometry(mask)
    settings = {
        **scenario.settings,
        "elevation_basis": "assumed",
        "method": "paved-barycenter",
        "overlay": "estimated-planning-zone",
    }
    overlay = None
    if site:
        tx_m = float(scenario.surface[site["y"], site["x"]]) + scenario.mount
        site["effective_tx_m"] = tx_m
        settings["effective_tx_m"] = tx_m
        pixels, distances = planning_zone(scenario.surface, tx_m, site["x"], site["y"])
        settings.update(distances)
        site.update(distances)
        overlay = "data:image/png;base64," + base64.b64encode(
            los.png(los.render(pixels), settings)
        ).decode("ascii")
    return dict(
        width=ids.shape[1],
        height=ids.shape[0],
        recommendation=site,
        suppressed_pixels=int(np.count_nonzero(mask != ids)),
        geometry=settings,
        message=None if site else "No valid rooftop found.",
        map=overlay,
        seconds=time.perf_counter() - start,
        interpretation=(
            "Green requires a surface below the antenna and distance at most 95% "
            "of the farthest valid pixel. Red is outside this estimated planning zone. "
            "This image-relative margin has no physical range, RF or statistical interpretation."
        ),
    )


def evaluate(ids, geometry=None):
    """Historical V3.0.3 scoring, kept for reproducibility outside the Studio UI."""
    start = time.perf_counter()
    validate_mask(ids)
    mask, cores, seeds = prepare_roofs(ids)
    mask = geometry.mask if geometry else obstruction_mask(ids, mask)
    cores[mask != 0] = 0
    seeds = [(x, y) for x, y in seeds if cores[y, x]]
    h, w = mask.shape
    counts = np.bincount(mask.ravel().astype(np.intp, copy=False), minlength=3)
    weighted = float(density.weighted_fraction(counts, WEIGHTS))
    site = overlay = step = None
    message = "No suitable rooftop was found in this image."
    if seeds:
        engine = Visibility(mask, geometry)
        best, targets, step = find_best(mask, cores, seeds, geometry, engine=engine)
        if best is None and targets:
            message = "All height-aware rays are uncertain. No site or score is supported. Choose 2D or supply reliable elevations."
        elif best is None:
            message = "No suitable position could be evaluated because there are no outdoor targets."
        else:
            _, negative_assessed, y, x = best
            assessed = -negative_assessed
            outcomes = [engine.ray(x, y, tx, ty) for tx, ty in targets]
            clear = outcomes.count(CLEAR)
            blocked = outcomes.count(BLOCKED)
            fraction = clear / assessed
            site = dict(
                x=x,
                y=y,
                clear_rays=clear,
                obstructed_rays=blocked,
                obstructed_fraction=blocked / assessed,
                unassessed_rays=len(targets) - assessed,
                total_rays=len(targets),
                assessed_rays=assessed,
                los_fraction=fraction,
                density_fraction=weighted,
                score=suitability(fraction, weighted),
            )
            overlay = visibility_map(engine, site)
            message = None
    return dict(
        width=w,
        height=h,
        radius=math.hypot(w, h),
        step=step,
        weights=list(WEIGHTS),
        class_counts=counts.tolist(),
        suppressed_pixels=int(np.count_nonzero(mask != ids)),
        density_fraction=weighted,
        recommendation=site,
        all_uncertain=bool(seeds and targets and site is None),
        geometry=method(geometry),
        message=message,
        map=overlay,
        seconds=time.perf_counter() - start,
        formula="100 * (0.75 * clear_rays / assessed_rays + 0.25 * (1 - D))",
        visibility="Initial host relaxed. Green 0 clear, red 2 obstructed, transparent 3 unassessed.",
        interpretation="Estimated geometric rooftop suitability with heuristic transient suppression. Global density is fixed across sites. RF coverage requires independent verification.",
    )


def export(result, original, kind):
    site = result["recommendation"]
    automatic_site = result["geometry"]["method"] == "paved-barycenter"

    def artifact(key):
        if key == "json":
            return json.dumps(
                {k: v for k, v in result.items() if k != "map"}, indent=2
            ).encode(), "application/json"
        if key == "csv":
            buf = io.StringIO(newline="")
            fields = elevation_columns(result["geometry"])
            if automatic_site:
                fields["method"] = result["geometry"]["method"]
            columns = tuple(site or ("x", "y")) if automatic_site else FIELDS
            writer = csv.DictWriter(buf, fieldnames=(*columns, *fields))
            writer.writeheader()
            if site:
                writer.writerow({**site, **fields})
            return buf.getvalue().encode(), "text/csv"
        with Image.open(io.BytesIO(original)) as source:
            image = source.convert("RGB")
        if site:
            with Image.open(
                io.BytesIO(base64.b64decode(result["map"].split(",")[1]))
            ) as overlay:
                rgba = overlay.convert("RGBA")
                image.paste(rgba, mask=rgba.getchannel("A").point(lambda p: p // 2))
            draw = ImageDraw.Draw(image)
            x, y = site["x"], site["y"]
            size = max(5, round(min(image.size) / 40))
            draw.ellipse(
                (x - size, y - size, x + size, y + size),
                fill="#195fe0",
                outline="white",
                width=max(1, size // 6),
            )
            draw.text((x, y), "A", anchor="mm", fill="white", font_size=size)
        return los.png(image, result["geometry"]), "image/png"

    if kind != "zip":
        return artifact(kind)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for key in ("png", "csv", "json"):
            z.writestr("antenna-placement." + key, artifact(key)[0])
        if site:
            z.writestr(
                "rooftop-clearance.png" if automatic_site else "rooftop-los.png",
                base64.b64decode(result["map"].split(",")[1]),
            )
    return buf.getvalue(), "application/zip"
