"""2D and height-aware visibility on the released model's native semantic class IDs."""

import base64
import csv
import io
import json
import time
import zipfile

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from app.backend.visibility import (
    BLOCKED,
    CLEAR,
    COLORS,
    UNASSESSED,
    Visibility,
    elevation_columns,
    method,
)

NAMES = {CLEAR: "Clear", BLOCKED: "Obstructed", UNASSESSED: "Unassessed"}
MAX_VISITS = 4_000_000


def supercover(x, y, tx, ty, *, rooftop=None):
    """Visit touched pixel squares including both side neighbors at exact corner ties."""
    dx, dy = abs(tx - x), abs(ty - y)
    sx, sy = (1 if tx > x else -1), (1 if ty > y else -1)
    ix = iy = 0
    yield x, y
    while ix < dx or iy < dy:
        decision = (2 * ix + 1) * dy - (2 * iy + 1) * dx
        if decision == 0:
            # While leaving a rooftop, visit simultaneous building contact
            # before outdoor contact, independent of the direction of travel.
            if rooftop is not None and rooftop[y + sy, x] == 0:
                yield x, y + sy
                yield x + sx, y
            else:
                yield x + sx, y
                yield x, y + sy
            x += sx
            y += sy
            ix += 1
            iy += 1
        elif decision < 0:
            x += sx
            ix += 1
        else:
            y += sy
            iy += 1
        yield x, y


def observer(ids, x, y, geometry=None):
    h, w = ids.shape
    if not (0 <= x < w and 0 <= y < h and ids[y, x] in (0, 2)):
        raise ValueError("Choose a building or paved observer inside the image.")


def inspect_ray(ids, x, y, tx, ty, radius, geometry=None):
    observer(ids, x, y, geometry)
    h, w = ids.shape
    if not (0 <= tx < w and 0 <= ty < h and (tx - x) ** 2 + (ty - y) ** 2 <= radius**2):
        raise ValueError("Select a target inside the image and analysis radius.")
    path = list(supercover(x, y, tx, ty))
    encountered = sorted({int(ids[py, px]) for px, py in path})
    audit = {}
    status = Visibility(ids, geometry).ray(x, y, tx, ty, audit)
    return dict(
        path=path,
        encountered=encountered,
        classification=NAMES[status],
        geometry=method(geometry),
        target=[tx, ty],
        elevation=audit or None,
    )


def analyze(ids, x, y, radius, step, geometry=None):
    start = time.perf_counter()
    observer(ids, x, y, geometry)
    if not (1 <= radius <= 12000 and 1 <= step <= 512):
        raise ValueError("Radius must be 1–12000 px and sampling step 1–512 px.")
    h, w = ids.shape
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    rows, cols = (y1 - y0 + step - 1) // step, (x1 - x0 + step - 1) // step
    if rows * cols * (1 + 3 * min(radius, max(x1 - x0, y1 - y0))) > MAX_VISITS:
        raise ValueError(
            "Ray budget exceeded. Increase the sampling step or reduce the radius."
        )
    engine = Visibility(ids, geometry)
    # Preserve the original sample population for all counts. Extra scoring
    # targets must not punch isolated pixels into the regular display grid.
    outdoor = ids[y, x] == 0
    out = engine.image(x, y, radius, outdoor)
    display = engine.display(out, x, y, radius, outdoor)
    counts = [0, 0, 0, 0]
    for top in range(y0, y1, step):
        for left in range(x0, x1, step):
            right, bottom = min(x1, left + step) - 1, min(y1, top + step) - 1
            tx, ty = (left + right) // 2, (top + bottom) // 2
            if (tx - x) ** 2 + (ty - y) ** 2 > radius**2:
                tx, ty = min(max(x, left), right), min(max(y, top), bottom)
                if (tx - x) ** 2 + (ty - y) ** 2 > radius**2:
                    continue
            if ids[y, x] == 0 and ids[ty, tx] == 0:
                continue
            code = engine.ray(x, y, tx, ty)
            counts[code] += 1
            out[ty, tx] = code
            if code == UNASSESSED:
                display[ty, tx] = UNASSESSED
    rays = counts[CLEAR] + counts[BLOCKED]
    evaluated = int((out != UNASSESSED).sum())
    stats = dict(
        observer=[x, y],
        observer_base="roof" if ids[y, x] == 0 else "ground",
        effective_tx_m=(
            float(geometry.surface[y, x] if ids[y, x] == 0 else geometry.ground_m(x, y))
            + geometry.mount
            if geometry
            else None
        ),
        radius=radius,
        step=step,
        estimated=step > 1,
        display_stride=engine.display_stride(radius),
        width=w,
        height=h,
        rays=rays,
        evaluated=evaluated,
        unevaluated=int(ids.size - evaluated),
        seconds=time.perf_counter() - start,
        geometry=method(geometry),
        clear_fraction=counts[CLEAR] / rays if rays else None,
        obstructed_fraction=counts[BLOCKED] / rays if rays else None,
        classes=[
            dict(
                name=NAMES[i],
                pixels=int((out == i).sum()),
                percent=100 * int((out == i).sum()) / evaluated if evaluated else None,
            )
            for i in (CLEAR, BLOCKED)
        ],
    )
    return display, stats


def png(image, geometry=None):
    stream = io.BytesIO()
    metadata = PngInfo()
    if geometry:
        metadata.add_text("geometry", json.dumps(geometry))
    image.save(stream, "PNG", pnginfo=metadata)
    return stream.getvalue()


def render(ids):
    img = Image.frombytes("P", (ids.shape[1], ids.shape[0]), ids.tobytes())
    img.putpalette([v for rgb in COLORS for v in rgb])
    img.info["transparency"] = UNASSESSED
    return img


def deliver(ids, stats, original, kind, opacity):
    image = render(ids)
    geometry = stats["geometry"]
    if kind == "view":
        return {
            **stats,
            "map": "data:image/png;base64,"
            + base64.b64encode(png(image, geometry)).decode("ascii"),
        }

    def artifact(key):
        if key == "map":
            return png(image, geometry), "png", "image/png"
        if key == "overlay":
            with Image.open(io.BytesIO(original)) as rgb:
                overlay = rgb.convert("RGB")
                rgba = image.convert("RGBA")
                overlay.paste(
                    rgba, mask=rgba.getchannel("A").point(lambda a: round(a * opacity))
                )
                return (
                    png(overlay, geometry),
                    "png",
                    "image/png",
                )
        if key == "json":
            return (
                json.dumps({**stats, "opacity": opacity}, indent=2).encode(),
                "json",
                "application/json",
            )
        buf = io.StringIO(newline="")
        fields = elevation_columns(geometry)
        writer = csv.writer(buf)
        writer.writerow(
            [
                "class",
                "pixels",
                "percent_of_evaluated",
                "observer_x",
                "observer_y",
                "radius_px",
                "sampling_px",
                "evaluated_pixels",
                "unevaluated_pixels",
                *fields,
            ]
        )
        for c in stats["classes"]:
            writer.writerow(
                [
                    c["name"],
                    c["pixels"],
                    c["percent"],
                    *stats["observer"],
                    stats["radius"],
                    stats["step"],
                    stats["evaluated"],
                    stats["unevaluated"],
                    *fields.values(),
                ]
            )
        return buf.getvalue().encode(), "csv", "text/csv"

    if kind != "zip":
        return artifact(kind)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for key in ("map", "overlay", "csv", "json"):
            content, ext, _ = artifact(key)
            stem = "statistics" if key in ("json", "csv") else key
            archive.writestr(f"{stem}.{ext}", content)
    return buf.getvalue(), "zip", "application/zip"
