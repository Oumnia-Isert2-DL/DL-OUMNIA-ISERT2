"""Geometric rays for maps and inspection, including legacy reference geometry."""

import math

import numpy as np
from numba import njit
from scipy import ndimage

CLEAR, BLOCKED, UNASSESSED = 0, 2, 3
COLORS = [(43, 169, 112), (0, 0, 0), (215, 76, 78), (0, 0, 0)]
ROOF_BREAK_M = 1.0
DISPLAY_BUDGET = 500_000_000


def roof_support(mask, surface, ground, gsd):
    """Separate structural interiors from stair-stepped edges and tiny DSM gaps."""
    roofs = mask == 0
    radius = max(1, round(3 * math.sqrt(mask.size) / 512))
    interior = ndimage.binary_erosion(roofs, iterations=radius)
    regions, count = ndimage.label(interior)
    if not count:
        interior = roofs
    if count > 1:
        nearest = ndimage.distance_transform_edt(
            ~interior, return_distances=False, return_indices=True
        )
        regions = regions[tuple(nearest)]
    else:
        regions = roofs.astype(np.int32)
    regions[~roofs] = 0
    profile = surface
    support = 1 + interior.astype(np.uint8)
    if ground is not None and gsd:
        # DSM matching smears eave discontinuities across multiple pixels.
        # Require interior support away from the final metre of eaves.
        # The median affects boundary evidence only, never intersections.
        depth = ndimage.distance_transform_edt(roofs) * gsd
        # A later contact grazing only the uncertain fringe of the same
        # predicted roof is insufficient evidence of structural re-entry.
        support = (depth > 0.20).astype(np.uint8) + (depth > 1.0).astype(np.uint8)
        profile = ndimage.median_filter(surface, size=5)
        # Preserve continuity only through a pixel-scale notch on an elevated
        # surface. A gap never becomes an obstacle or an eligible site.
        edge = ndimage.distance_transform_edt(~roofs) * gsd <= 0.20
        high = (surface - ground) >= 3
        bridge = (mask == 2) & edge & high
        regions[bridge] = -1
    return regions, support, profile


BUILDING_M = 15.0
MOUNT_M = 10.0
RECEIVER_M = 1.5


class AssumedGeometry:
    """Scenario inputs only. No reference elevation or shadow estimates."""

    def __init__(
        self, mask, building_height=BUILDING_M, mount=MOUNT_M, receiver=RECEIVER_M
    ):
        self.mask = mask
        self.gsd = None
        self.mount = mount
        self.receiver = receiver
        self.ground = np.zeros(mask.shape, dtype=np.float64)
        self.surface = np.where(mask == 0, building_height, 0.0)
        self.z = self.surface
        self.settings = dict(
            mode="assumed",
            source="assumed",
            terrain="Flat ground at 0 m",
            building_height=building_height,
            vegetation_height=0.0,
            mount=mount,
            receiver=receiver,
        )

    def ground_m(self, x, y):
        return 0.0


@njit(cache=True, inline="always")
def ray_height(z_tx, z_rx, t):
    return (1.0 - t) * z_tx + t * z_rx


@njit(cache=True, inline="always")
def transmitter_height(data, x, y):
    """Use the observer's filtered class for both the ray and its readout."""
    mask, _, _, _, surface, ground, mount, _, _ = data
    base = surface[y, x] if mask[y, x] == 0 else ground[y, x]
    return base + mount


@njit(cache=True)
def trace(data, x, y, tx, ty):
    """Supercover ray. Return a binary decision or no assessment, plus first hit."""
    mask, regions, core, profile, surface, ground, _, receiver, vertical = data
    host = regions[y, x] if mask[y, x] == 0 else 0
    origin_zone = host
    z_tx = transmitter_height(data, x, y)
    if vertical and (not math.isfinite(z_tx) or not math.isfinite(ground[ty, tx])):
        return UNASSESSED, -1, -1
    dx, dy = tx - x, ty - y
    d2 = dx * dx + dy * dy
    if d2 == 0:
        return CLEAR, -1, -1
    z_rx = ground[ty, tx] + receiver
    ax, ay = abs(dx), abs(dy)
    sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
    ix = iy = 0
    unknown = False
    previous = low = peak = profile[y, x]
    while ix < ax or iy < ay:
        decision = (2 * ix + 1) * ay - (2 * iy + 1) * ax
        # At a corner, test both side contacts but neither alone constitutes
        # crossing out of the host. Only the entered cell changes ray state.
        corner = decision == 0
        for k in range(3 if corner else 1):
            entering = not corner or k == 2
            px = x + (ix + int(decision <= 0 and k != 1)) * sx
            py = y + (iy + int(decision >= 0 and (not corner or k != 0))) * sy
            kind = mask[py, px]
            zone = regions[py, px]
            if kind != 0 and entering and zone != -1:
                host = 0
            if kind == 2 or (kind == 1 and not vertical):
                continue
            height = surface[py, px]
            if host and kind == 0:
                same = zone == host
                if entering and same and vertical and core[py, px] == 2:
                    # Test steps and valleys only on supported roof interiors.
                    # DSM drops on the final eave cannot create a second roof.
                    level = profile[py, px]
                    if abs(level - previous) >= ROOF_BREAK_M or (
                        peak - low >= ROOF_BREAK_M and level - low >= ROOF_BREAK_M
                    ):
                        same = False
                    previous = level
                    if level > peak:
                        peak = low = level
                    elif level < low:
                        low = level
                if same:
                    continue
                if entering:
                    host = 0
            if origin_zone and zone == origin_zone and not core[py, px] and vertical:
                continue
            if not vertical:
                return BLOCKED, px, py
            if not math.isfinite(height):
                unknown = True
                continue
            along = (px - x) * dx + (py - y) * dy
            if height >= ray_height(z_tx, z_rx, along / d2):
                return BLOCKED, px, py
        if decision <= 0:
            ix += 1
        if decision >= 0:
            iy += 1
    return (UNASSESSED if unknown else CLEAR), -1, -1


@njit(cache=True)
def raster(data, x, y, radius, step, outdoor):
    mask = data[0]
    h, w = mask.shape
    result = np.full((h, w), UNASSESSED, np.uint8)
    for ty in range(max(0, y - radius), min(h, y + radius + 1), step):
        for tx in range(max(0, x - radius), min(w, x + radius + 1), step):
            if (outdoor and mask[ty, tx] == 0) or (tx - x) ** 2 + (
                ty - y
            ) ** 2 > radius**2:
                continue
            result[ty, tx] = trace(data, x, y, tx, ty)[0]
    return result


def method(geometry):
    """Identify the shared ranking, map and exact-inspection algorithm in exports."""
    settings = geometry.settings if geometry else {"mode": "2d"}
    basis = {"height": "measured", "assumed": "assumed", "2d": "2d"}
    return {
        **settings,
        "elevation_basis": basis[settings["mode"]],
        "method": "studio-supercover-geometric"
        if isinstance(geometry, AssumedGeometry)
        else "studio-supercover-host-relaxed",
    }


def elevation_columns(settings):
    """Keep the legacy footprint CSV and include inputs for either elevation mode."""
    if settings["mode"] == "2d":
        return {}
    return dict(
        elevation_basis=settings["elevation_basis"],
        mount_m=settings["mount"],
        receiver_m=settings["receiver"],
        assumed_building_height_m=settings.get("building_height"),
        assumed_vegetation_height_m=settings.get("vegetation_height"),
    )


class Visibility:
    def __init__(self, mask, geometry=None):
        self.mask = mask
        self.geometry = geometry
        surface = (
            np.asarray(geometry.surface)
            if geometry
            else np.zeros(mask.shape, dtype=np.float64)
        )
        ground = (
            np.asarray(geometry.ground)
            if geometry and geometry.ground is not None
            else None
        )
        if isinstance(geometry, AssumedGeometry):
            # No host exemption on geometric rays. The origin still uses the roof
            # elevation, but a descending ray may intersect that same roof.
            regions = np.zeros(mask.shape, dtype=np.int32)
            core, profile = mask, surface
        else:
            regions, core, profile = roof_support(
                mask, surface, ground, geometry.gsd if geometry else None
            )
        self.data = (
            mask,
            regions,
            core,
            profile,
            surface,
            ground if ground is not None else surface,
            float(geometry.mount) if geometry else 0.0,
            float(geometry.receiver) if geometry else 0.0,
            geometry is not None,
        )

    def ray(self, x, y, tx, ty, audit=None):
        code, px, py = trace(self.data, int(x), int(y), int(tx), int(ty))
        g = self.geometry
        if audit is not None and g:

            def finite(value):
                return value if math.isfinite(value) else None

            tx_m = transmitter_height(self.data, x, y)
            rx_m = g.ground_m(tx, ty) + g.receiver
            audit.update(
                source=g.settings["source"],
                tx_ground_m=finite(g.ground_m(x, y)),
                tx_m=finite(tx_m),
                rx_ground_m=finite(g.ground_m(tx, ty)),
                rx_m=finite(rx_m),
                first_hit=None,
            )
            if code == BLOCKED:
                dx, dy = tx - x, ty - y
                t = ((px - x) * dx + (py - y) * dy) / (dx * dx + dy * dy)
                audit["first_hit"] = dict(
                    x=px,
                    y=py,
                    class_id=int(self.mask[py, px]),
                    t=t,
                    ground_m=finite(g.ground_m(px, py)),
                    height_agl_m=finite(g.z[py, px]),
                    surface_m=g.surface[py, px],
                    ray_m=ray_height(tx_m, rx_m, t),
                )
        return code

    def display_stride(self, radius):
        h, w = self.mask.shape
        width, height = min(w, 2 * radius + 1), min(h, 2 * radius + 1)
        visits = width * height * (width + height + min(width, height))
        return max(1, math.ceil(math.sqrt(visits / DISPLAY_BUDGET)))

    def image(self, x, y, radius, outdoor=False):
        return raster(
            self.data, int(x), int(y), int(radius), self.display_stride(radius), outdoor
        )

    def display(self, samples, x, y, radius, outdoor):
        """Reconstruct the regular display grid only. Never count copies as traced rays."""
        stride = self.display_stride(radius)
        if stride == 1:
            return samples
        h, w = self.mask.shape
        left, top = max(0, x - radius), max(0, y - radius)
        bottom, right = min(h, y + radius + 1), min(w, x + radius + 1)

        # Align nearest neighbors to the actual sample origin, including a
        # partial final cell. An ordinary resize shifts the outer samples.
        def nearest(start, stop):
            offsets = np.arange(stop - start)
            indices = (offsets + stride // 2) // stride
            return start + stride * np.minimum(indices, (stop - start - 1) // stride)

        window = np.s_[top:bottom, left:right]
        result = np.full_like(samples, UNASSESSED)
        region = result[window]
        region[:] = samples[np.ix_(nearest(top, bottom), nearest(left, right))]
        # The source palette includes transparent unknowns. Also clip the
        # reconstructed cells to the exact native target domain.
        if outdoor:
            region[self.mask[window] == 0] = UNASSESSED
        if radius**2 < max(x, w - 1 - x) ** 2 + max(y, h - 1 - y) ** 2:
            yy, xx = np.ogrid[top:bottom, left:right]
            region[(xx - x) ** 2 + (yy - y) ** 2 > radius**2] = UNASSESSED
        return result
