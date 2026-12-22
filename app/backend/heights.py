"""Archived reference elevations used by the measured-geometry regression tests."""

import numpy as np
from scipy import ndimage

from app.backend import elevation, placement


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
