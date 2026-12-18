"""Build the local demo elevation cache from the official ISPRS normalization archive."""

import argparse
import hashlib
from pathlib import Path

import laspy
import numpy as np
from PIL import Image

from app.backend.elevation import BOX, CACHE, DIGEST


def prepare(laz, ndsm):
    # The LAZ is the original surface model, quantized to centimetres in XYZ.
    for path, expected in (
        (laz, "f41d352b46e748caf5b9b2086f8d908c6dc83ce813625d75dbf8647636f4db9b"),
        (ndsm, "83e300ad223a07eac8cda44f382b452a7fed39a4767b4668d0687368e9fa19b9"),
    ):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected ISPRS source file: {path}")

    left, top, right, bottom = BOX
    with Image.open(ndsm) as image:
        height = np.asarray(image.crop(BOX))
    # Archive README specifies decimetres above terrain, clipped at 255.
    if height.max() >= 255:
        raise ValueError("Saturated nDSM values in crop")
    surface = np.empty(height.shape)
    with laspy.open(laz) as reader:
        reader.seek(top * 6000)
        for row in range(top, bottom, 32):
            pts = reader.read_points(32 * 6000)
            x, y, z = [
                np.asarray(v).reshape(32, 6000)[:, left:right]
                for v in (pts.x, pts.y, pts.z)
            ]
            # Pixel centres from the official TOP RGB world file, north up.
            dx = x - (366976.525 + np.arange(left, right) * 0.05)
            dy = y - (5807362.575 - np.arange(row, row + 32)[:, None] * 0.05)
            if max(abs(dx).max(), abs(dy).max()) > 0.005001:
                raise ValueError("DSM coordinates do not match the RGB grid")
            surface[row - top : row - top + 32] = z
    raw = np.stack([np.rint(surface * 100), height]).astype("<i2").tobytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected elevation crop. Check inputs and JPEG decoder.")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(raw)
    print(f"Verified 512 × 512 reference at {CACHE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("laz", type=Path)
    parser.add_argument("ndsm", type=Path)
    args = parser.parse_args()
    prepare(args.laz, args.ndsm)
