"""Verified local ISPRS 6_10 elevation pair. Never select by filename or size."""

import hashlib
from pathlib import Path

import numpy as np

CACHE = Path(__file__).resolve().parents[1] / ".cache" / "potsdam-6_10-elevation.bin"
DIGEST = "77edd04290c61b7f6d72fd6bacdb6c0ab3e1fc125085f8a02c8f59ad8845808a"
BOX = (1536, 3584, 2048, 4096)
SOURCE = "ISPRS Potsdam 6_10 DSM + nDSM (ownapproach)"


def matches(image):
    return (
        image.size == (512, 512)
        and hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
        == "a7ccc7fb0e50dabf59f9a2c0deb9fb0baae6469ce4e28fff32d49014f226da56"
    )


def load(is_demo, path=CACHE):
    if not is_demo:
        return None
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        return None
    surface_cm, height_dm = np.frombuffer(raw, dtype="<i2").reshape(2, 512, 512)
    return surface_cm / 100, height_dm / 10
