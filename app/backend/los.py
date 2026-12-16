"""Conservative 2D visibility on the released model's native semantic class IDs."""

import base64
import csv
import io
import json
import time
import zipfile

import numpy as np
from PIL import Image

NAMES = (
    "Potentially clear",
    "Vegetation-affected",
    "Building-obstructed",
    "Not evaluated",
)
COLORS = [(43, 169, 112), (239, 174, 63), (215, 76, 78), (98, 111, 129)]
MAX_VISITS = 4_000_000


def supercover(x, y, tx, ty):
    """Visit touched pixel squares including both side neighbors at exact corner ties."""
    dx, dy = abs(tx - x), abs(ty - y)
    sx, sy = (1 if tx > x else -1), (1 if ty > y else -1)
    ix = iy = 0
    yield x, y
    while ix < dx or iy < dy:
        decision = (2 * ix + 1) * dy - (2 * iy + 1) * dx
        if decision == 0:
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


def observer(ids, x, y):
    h, w = ids.shape
    if not (0 <= x < w and 0 <= y < h and ids[y, x] == 2):
        raise ValueError(
            "Place the observation point on a paved pixel inside the image."
        )


def inspect_ray(ids, x, y, tx, ty, radius):
    observer(ids, x, y)
    h, w = ids.shape
    if not (0 <= tx < w and 0 <= ty < h and (tx - x) ** 2 + (ty - y) ** 2 <= radius**2):
        raise ValueError("Select a target inside the image and analysis radius.")
    path = list(supercover(x, y, tx, ty))
    encountered = sorted({int(ids[py, px]) for px, py in path})
    status = 2 if 0 in encountered else 1 if 1 in encountered else 0
    return dict(
        path=path,
        encountered=encountered,
        classification=NAMES[status],
        target=[tx, ty],
    )


def analyze(ids, x, y, radius, step):
    start = time.perf_counter()
    observer(ids, x, y)
    if not (1 <= radius <= 4096 and 1 <= step <= 256):
        raise ValueError("Radius must be 1–4096 px and sampling step 1–256 px.")
    h, w = ids.shape
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    rows = (y1 - y0 + step - 1) // step
    cols = (x1 - x0 + step - 1) // step
    bound = rows * cols * (1 + 3 * min(radius, max(x1 - x0, y1 - y0)))
    if bound > MAX_VISITS:
        raise ValueError(
            "Ray budget exceeded. Increase the sampling step or reduce the radius."
        )
    samples = np.full((rows, cols), 3, np.uint8)
    rays = 0
    for row in range(rows):
        top = y0 + row * step
        bottom = min(top + step, y1) - 1
        for col in range(cols):
            left = x0 + col * step
            right = min(left + step, x1) - 1
            tx, ty = (left + right) // 2, (top + bottom) // 2
            if (tx - x) ** 2 + (ty - y) ** 2 > radius**2:
                tx, ty = min(max(x, left), right), min(max(y, top), bottom)
                if (tx - x) ** 2 + (ty - y) ** 2 > radius**2:
                    continue
            rays += 1
            result = 0
            for px, py in supercover(x, y, tx, ty):
                label = ids[py, px]
                if label == 0:
                    result = 2
                    break
                if label == 1:
                    result = 1
            samples[row, col] = result
    out = np.full((h, w), 3, np.uint8)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    patch = samples[(yy - y0) // step, (xx - x0) // step]
    # Preserve the actual endpoint class even in a sampled block.
    np.maximum(patch, 2 - ids[y0:y1, x0:x1], out=patch)
    patch[(xx - x) ** 2 + (yy - y) ** 2 > radius**2] = 3
    out[y0:y1, x0:x1] = patch
    out[y, x] = 0  # The zero-length ray stays on the paved observation pixel.
    counts = np.bincount(out.ravel(), minlength=4)
    evaluated = int(counts[:3].sum())
    stats = dict(
        observer=[x, y],
        radius=radius,
        step=step,
        estimated=step > 1,
        width=w,
        height=h,
        rays=rays,
        evaluated=evaluated,
        unevaluated=int(counts[3]),
        seconds=time.perf_counter() - start,
        classes=[
            dict(
                name=name,
                pixels=int(counts[i]),
                percent=100 * int(counts[i]) / evaluated if i < 3 else None,
            )
            for i, name in enumerate(NAMES)
        ],
    )
    return out, stats


def png(image):
    stream = io.BytesIO()
    image.save(stream, "PNG")
    return stream.getvalue()


def render(ids):
    img = Image.frombytes("P", (ids.shape[1], ids.shape[0]), ids.tobytes())
    img.putpalette([v for rgb in COLORS for v in rgb])
    return img


def deliver(ids, stats, original, kind, opacity):
    image = render(ids)
    if kind == "view":
        return {
            **stats,
            "map": "data:image/png;base64,"
            + base64.b64encode(png(image)).decode("ascii"),
        }

    def artifact(key):
        if key == "map":
            return png(image), "png", "image/png"
        if key == "overlay":
            with Image.open(io.BytesIO(original)) as rgb:
                return (
                    png(Image.blend(rgb.convert("RGB"), image.convert("RGB"), opacity)),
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
