"""Read-only, bounded-memory audit of an img_dir/ann_dir segmentation dataset.

No network access, transformations, semantic remapping, or partition changes.
Only explicitly requested reports outside the dataset root are written.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import warnings
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from PIL import Image
from PIL import __version__ as pillow_version

RASTER_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif"}
CROP_PATTERN = re.compile(r"^(\d+_\d+)_(\d+)_(\d+)_(\d+)_(\d+)$")
LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"


def parse_crop(stem):
    """Interpret scene_row_scene_col_x0_y0_x1_y1, without assuming georeferencing."""
    match = CROP_PATTERN.fullmatch(stem)
    if not match:
        return None
    scene, *coordinates = match.groups()
    x0, y0, x1, y1 = map(int, coordinates)
    if x1 <= x0 or y1 <= y0:
        return None
    return scene, (x0, y0, x1, y1)


def overlap_area(first, second):
    return max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0, min(first[3], second[3]) - max(first[1], second[1])
    )


def rectangle_union_area(boxes):
    """Sweep the x boundaries; count source coordinates once despite overlap."""
    boundaries = sorted({x for box in boxes for x in (box[0], box[2])})
    area = 0
    for left, right in zip(boundaries, boundaries[1:]):
        intervals = sorted((y0, y1) for x0, y0, x1, y1 in boxes if x0 < right and x1 > left)
        covered, end = 0, -1
        for start, stop in intervals:
            covered += max(0, stop - max(start, end))
            end = max(end, stop)
        area += (right - left) * covered
    return area


def _raise_walk_error(error):
    raise error


def discover_files(directory):
    """Do not traverse symlinks or download caches; inventory sidecars separately."""
    rasters, other, symlinks = [], [], []
    if directory.is_symlink():
        return rasters, other, [directory]
    if not directory.is_dir():
        return rasters, other, symlinks
    for current, directories, files in os.walk(directory, followlinks=False, onerror=_raise_walk_error):
        for name in list(directories):
            path = Path(current) / name
            if path.is_symlink():
                symlinks.append(path)
                directories.remove(name)
            elif name == ".cache":
                directories.remove(name)
        for name in files:
            path = Path(current) / name
            if path.is_symlink():
                symlinks.append(path)
            elif path.suffix.lower() in RASTER_SUFFIXES:
                rasters.append(path)
            else:
                other.append(path)
    return sorted(rasters), sorted(other), sorted(symlinks)


def inspect_file(path, *, is_mask, max_unique_values=4096, max_image_pixels=64_000_000):
    """Read and validate one file; retained memory is bounded by one decoded image."""
    record = {"status": "ok", "path": str(path)}
    try:
        before = path.stat()
        with path.open("rb") as stream:
            header = stream.read(256)
            stream.seek(0)
            record["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        if header.startswith(LFS_HEADER):
            record.update(status="lfs_pointer", error="Unmaterialized Git LFS pointer; no download attempted")
            return record
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                if image.width * image.height > max_image_pixels:
                    raise ValueError(f"Image exceeds safety limit of {max_image_pixels} pixels")
                image.verify()  # Includes PNG chunk CRC checks.
            with Image.open(path) as image:
                if getattr(image, "n_frames", 1) != 1:
                    raise ValueError("Multiframe raster: not silently auditing only the first frame")
                image.load()  # Force complete raster decoding, including truncated payloads.
                record.update(
                    width=image.width, height=image.height, mode=image.mode,
                    format=image.format, channels=len(image.getbands()),
                    pixels=image.width * image.height, metadata_keys=sorted(image.info),
                )
                if header.startswith(b"\x89PNG\r\n\x1a\n") and len(header) >= 26:
                    record["png_bit_depth"] = header[24]
                if is_mask:
                    try:
                        colors = image.getcolors(maxcolors=max_unique_values)
                    except ValueError:
                        # Pillow cannot use getcolors on I;16; inspect stored values
                        # without converting their numeric representation.
                        counts = Counter()
                        pixels = image.load()
                        for y in range(image.height):
                            for x in range(image.width):
                                counts[pixels[x, y]] += 1
                                if len(counts) > max_unique_values:
                                    break
                            if len(counts) > max_unique_values:
                                break
                        colors = None if len(counts) > max_unique_values else [(n, v) for v, n in counts.items()]
                    if colors is None:
                        record["histogram_error"] = f"More than {max_unique_values} unique values; histogram not counted"
                    else:
                        record["values"] = {json.dumps(value, separators=(",", ":")): count for count, value in colors}
                        if image.mode == "P":
                            palette = image.getpalette("RGB")
                            record["palette"] = {
                                str(index): palette[index * 3:index * 3 + 3]
                                for _, index in colors
                            }
                            # Transparency is separate from the stored palette indices.
                            transparency = image.info.get("transparency")
                            record["transparency"] = transparency.hex() if isinstance(transparency, bytes) else transparency
                else:
                    digest = hashlib.sha256(f"{image.mode}:{image.size}:".encode())
                    digest.update(image.tobytes())
                    if image.mode == "P":
                        digest.update(bytes(image.getpalette("RGB")))
                        digest.update(repr(image.info.get("transparency")).encode())
                    record["decoded_sha256"] = digest.hexdigest()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            record.update(status="changed_during_audit", error="File size or modification time changed while reading")
    except (OSError, ValueError, SyntaxError, OverflowError,
            Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        record.update(status="unreadable", error=f"{type(error).__name__}: {error}")
    return record


def _group_summary(directory, records, files_found, other, symlinks, annotations):
    decoded = [r for r in records if r["status"] == "ok"]
    summary = {
        "directory": directory,
        "raster_files_found": files_found,
        "files_attempted": sum(r["status"] != "not_inspected" for r in records),
        "files_decoded": len(decoded),
        "pixels_decoded": sum(r["pixels"] for r in decoded),
        "status_counts": dict(Counter(r["status"] for r in records)),
        "dimensions_width_height": dict(Counter(f"{r['width']}x{r['height']}" for r in decoded)),
        "modes": dict(Counter(r["mode"] for r in decoded)),
        "formats": dict(Counter(r["format"] for r in decoded)),
        "channel_counts": dict(Counter(str(r["channels"]) for r in decoded)),
        "png_bit_depths": dict(Counter(str(r["png_bit_depth"]) for r in decoded if "png_bit_depth" in r)),
        "other_files": other,
        "symlinks_not_followed": symlinks,
        "examples": decoded[:2],
    }
    if annotations is not None:
        summary["annotations"] = annotations
    return summary


def _spatial_analysis(records):
    scenes = defaultdict(list)
    unparsed = []
    for record in records:
        crop = parse_crop(Path(record["path"]).stem)
        if crop is None:
            unparsed.append(record["path"])
        else:
            scene, box = crop
            scenes[scene].append((record["split"], box, record["path"]))
    scene_summaries, cross_overlaps = {}, []
    within_count = 0
    for scene, entries in sorted(scenes.items()):
        boxes = [box for _, box, _ in entries]
        overlaps = []
        for first, second in combinations(entries, 2):
            area = overlap_area(first[1], second[1])
            if area:
                detail = {"first": first[2], "second": second[2], "overlap_pixels": area}
                if first[0] == second[0]:
                    within_count += 1
                    overlaps.append(detail)
                else:
                    cross_overlaps.append(detail)
        patch_area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in boxes)
        union_area = rectangle_union_area(boxes)
        scene_summaries[scene] = {
            "files_by_split": dict(Counter(split for split, _, _ in entries)),
            "x_starts": sorted({box[0] for box in boxes}),
            "y_starts": sorted({box[1] for box in boxes}),
            "coordinate_extent": [min(b[0] for b in boxes), min(b[1] for b in boxes),
                                  max(b[2] for b in boxes), max(b[3] for b in boxes)],
            "patch_coordinate_pixels": patch_area,
            "unique_coordinate_pixels": union_area,
            "repeated_coordinate_pixels": patch_area - union_area,
            "within_split_overlap_pairs": len(overlaps),
            "overlap_examples": overlaps[:2],
        }
    adjacent = []
    for first, second in combinations(sorted(scenes), 2):
        a, b = tuple(map(int, first.split("_"))), tuple(map(int, second.split("_")))
        first_splits = {split for split, _, _ in scenes[first]}
        second_splits = {split for split, _, _ in scenes[second]}
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 and any(x != y for x in first_splits for y in second_splits):
            adjacent.append([first, second])
    duplicates = defaultdict(list)
    for record in records:
        if "decoded_sha256" in record and record["status"] == "ok":
            duplicates[record["decoded_sha256"]].append(record)
    cross_duplicates = [
        [record["path"] for record in group]
        for group in duplicates.values() if len({record["split"] for record in group}) > 1
    ]
    return {
        "filename_interpretation": "scene_row_scene_col_x0_y0_x1_y1 (hypothesis checked against raster dimensions)",
        "files_with_recognized_crop_names": sum(len(entries) for entries in scenes.values()),
        "unrecognized_names": unparsed,
        "scenes": scene_summaries,
        "shared_scene_ids": [scene for scene, info in scene_summaries.items() if len(info["files_by_split"]) > 1],
        "cross_split_coordinate_overlaps": cross_overlaps,
        "within_split_overlap_pairs": within_count,
        "cross_split_identical_decoded_images": cross_duplicates,
        "cross_split_adjacent_scene_ids": adjacent,
        "unique_coordinate_pixels": sum(info["unique_coordinate_pixels"] for info in scene_summaries.values()),
        "repeated_coordinate_pixels": sum(info["repeated_coordinate_pixels"] for info in scene_summaries.values()),
    }


def audit_dataset(root, *, max_files_per_group=None, max_unique_values=4096,
                  max_image_pixels=64_000_000, progress=None):
    root = Path(root).resolve()
    if not root.is_dir() or not any((root / name).is_dir() for name in ("img_dir", "ann_dir")):
        raise ValueError("Dataset root must contain img_dir and/or ann_dir split directories")
    if max_files_per_group is not None and max_files_per_group < 1:
        raise ValueError("max_files_per_group must be positive")
    if max_unique_values < 1 or max_image_pixels < 1:
        raise ValueError("Safety limits must be positive")
    splits = sorted({p.name for role in ("img_dir", "ann_dir") if (root / role).is_dir()
                     for p in (root / role).iterdir() if p.is_dir() and not p.is_symlink()})
    if not splits:
        raise ValueError("No split directories found")
    result = {
        "schema_version": 1, "dataset_root": root.as_posix(),
        "software": {"python": platform.python_version(), "pillow": pillow_version},
        "settings": {"max_files_per_group": max_files_per_group, "max_unique_values": max_unique_values,
                     "max_image_pixels": max_image_pixels},
        "groups": {}, "pairing": {}, "issues": [],
        "root_sidecar_files": sorted(p.name for p in root.iterdir() if p.is_file()),
    }
    fingerprint = hashlib.sha256()
    all_records, image_records = {}, []
    provenance = Counter()
    metadata_checked = metadata_matches = 0
    attempted = 0
    for split in splits:
        for role in ("img_dir", "ann_dir"):
            directory = root / role / split
            paths, other, links = discover_files(directory)
            if not directory.is_dir():
                result["issues"].append({"kind": "missing_directory", "path": f"{role}/{split}"})
            elif not paths:
                result["issues"].append({"kind": "empty_raster_directory", "path": f"{role}/{split}"})
            records = []
            group_values, palette_colors = defaultdict(Counter), Counter()
            histogram_pixels = example_count = 0
            for index, path in enumerate(paths):
                relative = path.relative_to(root).as_posix()
                record = {"path": relative, "status": "not_inspected", "split": split,
                          "key": path.relative_to(directory).with_suffix("").as_posix()}
                if max_files_per_group is None or index < max_files_per_group:
                    inspected = inspect_file(path, is_mask=role == "ann_dir",
                                             max_unique_values=max_unique_values, max_image_pixels=max_image_pixels)
                    inspected["path"] = relative
                    record.update(inspected)
                    attempted += 1
                    fingerprint.update((relative + ":" + record.get("sha256", record["status"]) + "\n").encode())
                    if record["status"] == "ok" and "values" in record:
                        counts = group_values[record["mode"]]
                        palette_counts = {(index, tuple(color)): record["values"][index]
                                          for index, color in record.get("palette", {}).items()}
                        if (len(counts.keys() | record["values"].keys()) > max_unique_values
                                or len(palette_colors.keys() | palette_counts.keys()) > max_unique_values):
                            record["histogram_error"] = "Group histogram limit reached; this mask was not counted"
                        else:
                            counts.update(record["values"])
                            palette_colors.update(palette_counts)
                            histogram_pixels += record["pixels"]
                    if record["status"] != "ok" or "histogram_error" in record:
                        result["issues"].append({"kind": record["status"] if record["status"] != "ok" else "histogram_limit",
                                                 "path": relative, "detail": record.get("error", record.get("histogram_error"))})
                    crop = parse_crop(path.stem)
                    if crop and record["status"] == "ok":
                        _, (x0, y0, x1, y1) = crop
                        if (x1 - x0, y1 - y0) != (record["width"], record["height"]):
                            result["issues"].append({"kind": "filename_dimension_mismatch", "path": relative})
                    metadata = root.parent / ".cache/huggingface/download" / root.name / (relative + ".metadata")
                    if metadata.is_file():
                        try:
                            lines = metadata.read_text(encoding="utf-8").splitlines()
                            provenance[lines[0]] += 1
                            if len(lines) > 1 and re.fullmatch(r"[0-9a-f]{64}", lines[1]) and record["status"] == "ok":
                                metadata_checked += 1
                                if lines[1] == record["sha256"]:
                                    metadata_matches += 1
                                else:
                                    result["issues"].append({"kind": "download_checksum_mismatch", "path": relative})
                        except (OSError, UnicodeError, IndexError) as error:
                            result["issues"].append({"kind": "unreadable_download_metadata", "path": str(metadata), "detail": str(error)})
                    if progress and attempted % 250 == 0:
                        progress(f"Inspected {attempted:,} files")
                    # Keep at most two per-file histograms as examples; all other
                    # frequencies are already in the bounded group histogram.
                    if record["status"] == "ok":
                        example_count += 1
                        if example_count > 2:
                            for name in ("values", "palette", "transparency"):
                                record.pop(name, None)
                records.append(record)
            all_records[(role, split)] = records
            if role == "img_dir":
                image_records.extend(records)
            annotations = None if role == "img_dir" else {
                "pixels_counted": histogram_pixels,
                "stored_values_by_mode": {mode: dict(sorted(counts.items())) for mode, counts in sorted(group_values.items())},
                "palette_display_colors": [{"stored_index": int(index), "rgb": list(rgb), "pixels": count}
                                           for (index, rgb), count in sorted(palette_colors.items())],
            }
            result["groups"][f"{role}/{split}"] = _group_summary(
                f"{role}/{split}", records, len(paths), [p.relative_to(root).as_posix() for p in other],
                [p.relative_to(root).as_posix() for p in links], annotations,
            )
            for path in links:
                result["issues"].append({"kind": "symlink_not_followed", "path": path.relative_to(root).as_posix()})
        images, masks = defaultdict(list), defaultdict(list)
        for record in all_records[("img_dir", split)]:
            images[record["key"]].append(record)
        for record in all_records[("ann_dir", split)]:
            masks[record["key"]].append(record)
        missing_masks, missing_images = sorted(images.keys() - masks.keys()), sorted(masks.keys() - images.keys())
        ambiguous = sorted(key for key in images.keys() | masks.keys() if len(images[key]) > 1 or len(masks[key]) > 1)
        # defaultdict access above can create empty entries; require a single file on each side.
        pairs = [(images[key][0], masks[key][0]) for key in images.keys() & masks.keys()
                 if len(images[key]) == len(masks[key]) == 1]
        compared = mismatches = 0
        for image, mask in pairs:
            if image["status"] == mask["status"] == "ok":
                compared += 1
                if (image["width"], image["height"]) != (mask["width"], mask["height"]):
                    mismatches += 1
                    result["issues"].append({"kind": "paired_dimension_mismatch", "image": image["path"], "mask": mask["path"]})
        result["pairing"][split] = {
            "filename_pairs": len(pairs), "pairs_dimension_checked": compared,
            "pairs_not_dimension_checked": len(pairs) - compared, "dimension_mismatches": mismatches,
            "missing_masks": missing_masks, "missing_images": missing_images, "ambiguous_stems": ambiguous,
        }
        for kind, keys in (("missing_mask", missing_masks), ("missing_image", missing_images), ("ambiguous_stem", ambiguous)):
            for key in keys:
                result["issues"].append({"kind": kind, "split": split, "stem": key})
    groups = list(result["groups"].values())
    result["coverage"] = {
        "raster_files_found": sum(g["raster_files_found"] for g in groups),
        "files_attempted": attempted, "files_decoded": sum(g["files_decoded"] for g in groups),
        "raster_pixels_decoded": sum(g["pixels_decoded"] for g in groups),
        "mask_pixels_counted": sum(g.get("annotations", {}).get("pixels_counted", 0) for g in groups),
        "all_files_attempted": attempted == sum(g["raster_files_found"] for g in groups),
        "content_fingerprint_sha256": fingerprint.hexdigest(),
        "fingerprint_scope": "ordered relative paths and encoded-file SHA256s for attempted files only",
    }
    result["download_provenance"] = {
        "revision_counts": dict(provenance), "sha256_comparisons": metadata_checked,
        "sha256_matches": metadata_matches,
    }
    result["spatial"] = _spatial_analysis(image_records)
    return result


def render_markdown(result):
    coverage = result["coverage"]
    lfs_count = sum(g["status_counts"].get("lfs_pointer", 0) for g in result["groups"].values())
    unreadable_count = sum(g["status_counts"].get("unreadable", 0) for g in result["groups"].values())
    lines = ["# Dataset audit - Phase 1A", "", f"Dataset root: `{result['dataset_root']}`.", "",
             "Read-only inspection; no pixel conversion, remapping, partition changes, or network access.", "",
             f"Software: Python {result['software']['python']}; Pillow {result['software']['pillow']}.", "",
             "## Coverage and integrity", "",
             f"- Raster files discovered: **{coverage['raster_files_found']:,}**.",
             f"- Attempted: **{coverage['files_attempted']:,}**; fully decoded: **{coverage['files_decoded']:,}**.",
             f"- Decoded raster pixels (images plus masks): **{coverage['raster_pixels_decoded']:,}**.",
             f"- Mask pixels included in exact histograms: **{coverage['mask_pixels_counted']:,}**.",
             f"- All files attempted: **{coverage['all_files_attempted']}**. Histograms cover only successfully counted masks.",
             f"- Unmaterialized LFS pointer files: **{lfs_count:,}**; unreadable/corrupt files: **{unreadable_count:,}**.",
             f"- Integrity/histogram issues: **{len(result['issues'])}** (all details in the JSON report).", "",
             "Counts include repeated source pixels where existing patches overlap; they are not spatially deduplicated.", "",
             "| Directory | Found | Decoded | Pixels | Width x height | Mode | Format / channels / PNG bit depth |",
             "| --- | ---: | ---: | ---: | --- | --- | --- |"]
    for name, group in sorted(result["groups"].items()):
        lines.append(f"| `{name}` | {group['raster_files_found']:,} | {group['files_decoded']:,} | {group['pixels_decoded']:,} | "
                     f"{group['dimensions_width_height']} | {group['modes']} | {group['formats']} / {group['channel_counts']} / {group['png_bit_depths']} |")
    lines += ["", "## Pairing", "", "Relative stems within each split are matched, allowing different image/mask extensions.",
              "Ambiguous stems are reported rather than silently choosing a file.", "",
              "| Split | Filename pairs | Dimensions compared | Mismatches | Missing masks | Missing images | Ambiguous stems |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for split, pairing in result["pairing"].items():
        lines.append(f"| {split} | {pairing['filename_pairs']:,} | {pairing['pairs_dimension_checked']:,} | "
                     f"{pairing['dimension_mismatches']} | {len(pairing['missing_masks'])} | {len(pairing['missing_images'])} | {len(pairing['ambiguous_stems'])} |")
    lines += ["", "## Annotation encoding and observed values", "",
              "`L` means stored 8-bit grayscale values, not RGB colors. `P` means stored palette indices;",
              "display colors and transparency are recorded separately in JSON. RGB/RGBA masks are counted",
              "as complete color tuples. No semantic class name is inferred from a number or color.", "",
              "| Split / mode | Stored value | Pixel count | % of counted mask pixels in split |",
              "| --- | --- | ---: | ---: |"]
    for name, group in sorted(result["groups"].items()):
        if "annotations" not in group:
            continue
        hist = group["annotations"]
        for mode, counts in hist["stored_values_by_mode"].items():
            for value, count in sorted(counts.items(), key=lambda item: item[0]):
                lines.append(f"| {name.split('/')[-1]} / {mode} | `{value}` | {count:,} | {100 * count / hist['pixels_counted']:.6f} |")
    combined = defaultdict(Counter)
    for group in result["groups"].values():
        for mode, counts in group.get("annotations", {}).get("stored_values_by_mode", {}).items():
            combined[mode].update(counts)
    lines += ["", "Combined observed distribution (all counted masks; repeated crop pixels included):", "",
              "| Mode / stored value | Pixel count | % of all counted mask pixels |",
              "| --- | ---: | ---: |"]
    for mode, counts in sorted(combined.items()):
        for value, count in sorted(counts.items()):
            lines.append(f"| {mode} / `{value}` | {count:,} | {100 * count / coverage['mask_pixels_counted']:.6f} |")
    lines += ["", "Representative files (the JSON also records their hashes and per-file values):", ""]
    for name, group in sorted(result["groups"].items()):
        for example in group["examples"][:1]:
            lines.append(f"- `{example['path']}`: {example['width']}x{example['height']}, {example['mode']}; "
                         f"stored-value counts {example.get('values', 'not counted for RGB input images')}.")
    spatial = result["spatial"]
    scene_counts = Counter(split for scene in spatial["scenes"].values() for split in scene["files_by_split"])
    lines += ["", "## Existing partitions and spatial risk", "",
              f"Existing splits: {', '.join(result['pairing'])}. A missing test split is not created.",
              f"Filename convention: {spatial['filename_interpretation']}.",
              f"Recognized crop filenames: {spatial['files_with_recognized_crop_names']:,}; unrecognized: {len(spatial['unrecognized_names'])}.",
              f"Source-scene counts by existing split: {dict(scene_counts)}.",
              f"Source-scene IDs: {len(spatial['scenes'])}; shared across splits: {len(spatial['shared_scene_ids'])}.",
              f"Cross-split coordinate-overlap pairs within the same scene: {len(spatial['cross_split_coordinate_overlaps'])}.",
              f"Cross-split identical decoded-image groups: {len(spatial['cross_split_identical_decoded_images'])} (inspected images only).",
              f"Within-split positive-area crop-overlap pairs: {spatial['within_split_overlap_pairs']:,}.",
              f"Unique scene-coordinate pixels: {spatial['unique_coordinate_pixels']:,}; repeated patch-coordinate pixels: {spatial['repeated_coordinate_pixels']:,}.",
              "Coordinate statistics use ALL inventoried filenames, not a pixel sample; they depend on the filename interpretation.", "",
              "| Scene ID | Files by split | Coordinate extent | Unique pixels | Repeated patch pixels |",
              "| --- | --- | --- | ---: | ---: |"]
    for scene, info in spatial["scenes"].items():
        lines.append(f"| {scene} | {info['files_by_split']} | {info['coordinate_extent']} | {info['unique_coordinate_pixels']:,} | {info['repeated_coordinate_pixels']:,} |")
    lines += ["", f"Cross-split Manhattan-adjacent scene-ID pairs: {spatial['cross_split_adjacent_scene_ids']}.", "",
              "No shared scene IDs or pixel duplicates does not prove geographic independence. Adjacency is a",
              "filename-based hypothesis until checked against authoritative tile layout/georeferencing.", "",
              "## Download provenance and reproducibility", "",
              f"Cached download revisions: `{result['download_provenance']['revision_counts']}`.",
              f"Encoded-file SHA256 vs cached download checksums: {result['download_provenance']['sha256_matches']:,} matches / "
              f"{result['download_provenance']['sha256_comparisons']:,} comparisons.",
              f"Inspected-content fingerprint: `{coverage['content_fingerprint_sha256']}`.", "",
              "The fingerprint covers ordered relative paths plus SHA256 hashes of attempted files; it is not a hash of uninspected files.",
              "CRC verification, full decoding, streamed file hashes, and file-size/mtime checks are performed per attempted file.", "",
              "## Decisions still required", "",
              "Confirm the derivative dataset's numeric label semantics and ignore/background policy from its publisher.",
              "Define treatment of classes outside buildings, vegetation, and open/paved surfaces before any three-class mapping.",
              "Keep all overlapping crops from each source scene together; assess neighbouring-scene buffers before choosing a held-out protocol.",
              "The existing patch size and future 128x128 inputs require a later, separately reviewed preparation decision.",
              "No partition ratios, label map, preprocessing, or model changes are implemented by this audit.", ""]
    if result["issues"]:
        lines += ["## Reported issues", "", "```json", json.dumps(result["issues"], indent=2), "```", ""]
    return "\n".join(lines)


def validate_output_paths(root, paths):
    resolved_root = Path(root).resolve()
    destinations = [Path(path).resolve() for path in paths]
    if len(set(destinations)) != len(destinations):
        raise ValueError("JSON and Markdown outputs must be different files")
    for path in destinations:
        if path == resolved_root or resolved_root in path.parents:
            raise ValueError("Report outputs must be outside the original dataset root")
    return destinations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset/Potsdam_Dataset/potsdamRGB"))
    parser.add_argument("--json", type=Path, default=Path("docs/dataset_audit.json"))
    parser.add_argument("--report", type=Path, default=Path("docs/dataset_audit.md"))
    parser.add_argument("--context", type=Path, help="Optional reviewed Markdown interpretation to include in the report")
    parser.add_argument("--max-files-per-group", type=int, help="Deterministic sample per role/split; default audits every file")
    parser.add_argument("--max-unique-values", type=int, default=4096)
    parser.add_argument("--max-image-pixels", type=int, default=64_000_000)
    args = parser.parse_args(argv)
    try:
        json_path, markdown_path = validate_output_paths(args.dataset_root, [args.json, args.report])
        context = None
        if args.context:
            if args.context.resolve() in (json_path, markdown_path):
                raise ValueError("Context input must not be overwritten by an output")
            context_bytes = args.context.read_bytes()
            context = context_bytes.decode("utf-8")
        result = audit_dataset(args.dataset_root, max_files_per_group=args.max_files_per_group,
                               max_unique_values=args.max_unique_values, max_image_pixels=args.max_image_pixels,
                               progress=lambda message: print(message, file=sys.stderr, flush=True))
        if context is not None:
            result["reviewed_context"] = {"path": args.context.as_posix(),
                                          "sha256": hashlib.sha256(context_bytes).hexdigest()}
        markdown = render_markdown(result)
        if context is not None:
            markdown += "\n" + context.rstrip() + "\n"
        for path, content in ((json_path, json.dumps(result, indent=2) + "\n"),
                              (markdown_path, markdown)):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.exit(2, f"Audit failed: {error}\n")
    coverage = result["coverage"]
    print(f"Audited {coverage['files_attempted']:,}/{coverage['raster_files_found']:,} raster files; "
          f"decoded {coverage['files_decoded']:,}; counted {coverage['mask_pixels_counted']:,} mask pixels.")
    for name, group in sorted(result["groups"].items()):
        print(f"{name}: {group['files_decoded']:,}/{group['raster_files_found']:,} decoded; "
              f"sizes={group['dimensions_width_height']}; modes={group['modes']}")
        if "annotations" in group:
            print(f"  Stored-value pixel frequencies: {group['annotations']['stored_values_by_mode']}")
    print(f"Scene IDs: {len(result['spatial']['scenes'])}; shared across splits: {result['spatial']['shared_scene_ids']}; "
          f"within-split overlapping crop pairs: {result['spatial']['within_split_overlap_pairs']:,}.")
    print(f"Integrity/histogram issues: {len(result['issues'])}. See {markdown_path} and {json_path}.")
    return 1 if result["issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
