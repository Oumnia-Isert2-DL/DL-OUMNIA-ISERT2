"""Deterministic scene blocks and exclusive ownership of overlapping crop pixels."""

from collections import Counter
from itertools import combinations

import numpy as np

PARTITIONS = ("train", "val", "test")


def subtract_rectangle(rectangle, blocker):
    x0, y0, x1, y1 = rectangle
    a0, b0, a1, b1 = blocker
    left, top, right, bottom = max(x0, a0), max(y0, b0), min(x1, a1), min(y1, b1)
    if left >= right or top >= bottom:
        return [list(rectangle)]
    candidates = [(x0, y0, x1, top), (x0, bottom, x1, y1),
                  (x0, top, left, bottom), (right, top, x1, bottom)]
    return [list(box) for box in candidates if box[0] < box[2] and box[1] < box[3]]


def assign_ownership(records):
    """First (y0,x0,path) crop owns a source coordinate; only metadata is changed."""
    previous = {}
    for record in sorted(records, key=lambda r: (r["scene"], r["box"][1], r["box"][0], r["image"])):
        boxes = previous.setdefault(record["scene"], [])
        parts = [record["box"]]
        for earlier in boxes:
            parts = [piece for part in parts for piece in subtract_rectangle(part, earlier)]
        x0, y0, _, _ = record["box"]
        record["owned_rectangles"] = [[a - x0, b - y0, c - x0, d - y0] for a, b, c, d in parts]
        boxes.append(record["box"])


def ownership_mask(record):
    width, height = record["size"]
    owned = np.zeros((height, width), dtype=bool)
    for x0, y0, x1, y1 in record["owned_rectangles"]:
        owned[y0:y1, x0:x1] = True
    return owned


def evaluation_coordinates(record, patch_size=128):
    """A fixed nonoverlapping grid; discard tiles with no owned source pixels."""
    width, height = record["size"]
    if width % patch_size or height % patch_size:
        raise ValueError("Evaluation source dimensions must be divisible by patch size; no resizing is performed")
    coordinates = []
    for y in range(0, height, patch_size):
        for x in range(0, width, patch_size):
            if any(max(x, a) < min(x + patch_size, c) and max(y, b) < min(y + patch_size, d)
                   for a, b, c, d in record["owned_rectangles"]):
                coordinates.append((x, y))
    return coordinates


def _scene_coordinate(scene):
    fields = scene.split("_")
    if len(fields) != 2 or not all(field.isdigit() for field in fields):
        raise ValueError(f"Unrecognized scene identifier: {scene}")
    return tuple(map(int, fields))


def validate_scene_isolation(assignments, duplicate_scene_groups=(), gap=1):
    """An excluded scene strip separates all active grid blocks, including corners."""
    if any(partition not in (*PARTITIONS, "excluded") for partition in assignments.values()):
        raise ValueError("Unknown partition")
    for first, second in combinations(assignments, 2):
        if assignments[first] == assignments[second] or "excluded" in (assignments[first], assignments[second]):
            continue
        a, b = _scene_coordinate(first), _scene_coordinate(second)
        if max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= gap:
            raise ValueError(f"Cross-partition neighbouring scenes: {first}, {second}")
    for scenes in duplicate_scene_groups:
        active = {assignments[s] for s in scenes if assignments[s] != "excluded"}
        if len(active) > 1:
            raise ValueError("Identical decoded imagery would cross partitions")


def choose_scene_split(scene_counts, duplicate_scene_groups=(), targets=(24, 7, 7), minimum=(12, 4, 4)):
    """Search T-shaped scene blocks with a one-scene exclusion band, without RNG.

    Priorities: class presence and isolation; retain scenes; approach requested
    scene counts; then class-balance divergence. All decisions precede training.
    """
    scenes = sorted(scene_counts)
    positions = {scene: _scene_coordinate(scene) for scene in scenes}
    global_counts = np.sum([scene_counts[s][:3] for s in scenes], axis=0).astype(float)
    reference = global_counts / global_counts.sum()
    candidates = []
    for axis in (0, 1):
        primary = sorted({position[axis] for position in positions.values()})
        secondary = sorted({position[1 - axis] for position in positions.values()})
        for cut in primary:
            for train_high in (False, True):
                for second_cut in secondary:
                    for swap in (False, True):
                        assignments = {}
                        for scene, position in positions.items():
                            main, second = position[axis], position[1 - axis]
                            is_train = main >= cut + 2 if train_high else main <= cut
                            if is_train:
                                part = "train"
                            elif main == cut + 1 or second == second_cut + 1:
                                part = "excluded"
                            elif second <= second_cut:
                                part = "test" if swap else "val"
                            else:
                                part = "val" if swap else "test"
                            assignments[scene] = part
                        numbers = Counter(assignments.values())
                        if any(numbers[p] < n for p, n in zip(PARTITIONS, minimum)):
                            continue
                        counts = {p: np.sum([scene_counts[s][:3] for s in scenes if assignments[s] == p], axis=0)
                                  for p in PARTITIONS}
                        if any(np.any(counts[p] == 0) for p in PARTITIONS):
                            continue
                        try:
                            validate_scene_isolation(assignments, duplicate_scene_groups)
                        except ValueError:
                            continue
                        retained = sum(numbers[p] for p in PARTITIONS)
                        allocation_error = sum((numbers[p] - n) ** 2 for p, n in zip(PARTITIONS, targets))
                        balance_error = max(float(np.abs(counts[p] / counts[p].sum() - reference).sum()) for p in PARTITIONS)
                        rule = {"axis": "row" if axis == 0 else "column", "cut": cut,
                                "train_high": train_high, "secondary_cut": second_cut, "swap_val_test": swap}
                        key = (-retained, allocation_error, round(balance_error, 12), axis, cut, train_high, second_cut, swap)
                        candidates.append((key, assignments, rule, dict(numbers)))
    if not candidates:
        raise ValueError("No scene-block split satisfies isolation, minimum sizes, duplicate constraints and class presence")
    candidates.sort(key=lambda item: item[0])
    _, assignments, rule, _ = candidates[0]
    return assignments, {
        "method": "T-shaped grid blocks with one excluded scene band between active partitions",
        "targets": dict(zip(PARTITIONS, targets)), "minimum": dict(zip(PARTITIONS, minimum)),
        "candidate_count": len(candidates), "rule": rule,
        "selection_priority": ["isolation and three-class presence", "retained scene count",
                               "squared deviation from preferred scene counts", "class-balance divergence", "fixed tie order"],
        "top_candidates": [{"scene_counts": item[3], "retained": -item[0][0],
                            "allocation_error": item[0][1], "balance_divergence": item[0][2], "rule": item[2]}
                           for item in candidates[:10]],
        "geographic_independence_proven": False,
        "limitation": "Grid relationships are documented; world coordinates, metric buffer distances and global independence are unverified.",
    }
