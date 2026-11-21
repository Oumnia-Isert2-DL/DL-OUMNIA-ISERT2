"""Validate source content, count mapped labels and choose reproducible scene blocks."""

import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.audit_dataset import discover_files, parse_crop

from .labels import (
    CLASS_MAPPING,
    CLASS_NAMES,
    CONTRACT_ID,
    SOURCE_CLASSES,
    remap_mask,
    target_counts,
)
from .splits import (
    PARTITIONS,
    assign_ownership,
    choose_scene_split,
    evaluation_coordinates,
    ownership_mask,
)


def load_contract(path):
    contract = json.loads(Path(path).read_text(encoding="utf-8"))
    if (contract.get("contract_id") != CONTRACT_ID or contract.get("status") != "verified_published_loading_contract"
            or contract.get("raw_classes") != {str(i): name for i, name in enumerate(SOURCE_CLASSES, 1)}
            or contract.get("target_mapping") != {str(i): value for i, value in CLASS_MAPPING.items()}):
        raise ValueError("The six-ID label contract is absent, unverified or inconsistent")
    return contract


def _inventory(root):
    records = []
    for split in sorted(p.name for p in (root / "img_dir").iterdir() if p.is_dir()):
        images, _, image_links = discover_files(root / "img_dir" / split)
        masks, _, mask_links = discover_files(root / "ann_dir" / split)
        if image_links or mask_links:
            raise ValueError("Source symlinks are not allowed in the preparation manifest")
        image_keys, mask_keys = {}, {}
        for paths, keys, role in ((images, image_keys, "img_dir"), (masks, mask_keys, "ann_dir")):
            for path in paths:
                key = path.relative_to(root / role / split).with_suffix("").as_posix()
                if key in keys:
                    raise ValueError(f"Ambiguous source stem: {key}")
                keys[key] = path
        if set(image_keys) != set(mask_keys):
            raise ValueError(f"Unmatched source images/masks in {split}")
        for key in sorted(image_keys):
            crop = parse_crop(Path(key).name)
            if crop is None:
                raise ValueError(f"Source coordinates are not established for {key}")
            scene, box = crop
            width, height = box[2] - box[0], box[3] - box[1]
            if width < 128 or height < 128 or width % 128 or height % 128:
                raise ValueError("Sources must support a complete 128x128 grid without resizing")
            records.append({"image": image_keys[key].relative_to(root).as_posix(),
                            "mask": mask_keys[key].relative_to(root).as_posix(),
                            "original_split": split, "scene": scene, "box": list(box), "size": [width, height]})
    if not records:
        raise ValueError("No paired source records found")
    return sorted(records, key=lambda r: (r["scene"], r["box"][1], r["box"][0], r["image"]))


def _intersections(records):
    by_scene, links = defaultdict(list), defaultdict(list)
    for index, record in enumerate(records):
        by_scene[record["scene"]].append(index)
    for indices in by_scene.values():
        for first, second in combinations(indices, 2):
            a, b = records[first]["box"], records[second]["box"]
            box = [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]
            if box[0] < box[2] and box[1] < box[3]:
                links[first].append(((first, second), box))
                links[second].append(((first, second), box))
    return links


def _read_array(path, mode, size):
    try:
        with Image.open(path) as image:
            image.load()
            if image.mode != mode or list(image.size) != size:
                raise ValueError(f"Expected {mode} {size}, got {image.mode} {image.size}")
            return np.array(image, dtype=np.uint8)
    except (OSError, ValueError) as error:
        raise ValueError(f"Unreadable or invalid source {path}: {error}") from error


def inspect_sources(root, records, progress=None):
    """One decoded pair at a time; exact raw/owned counts and duplicate checks."""
    intersections = _intersections(records)
    overlap_hashes, file_hashes, duplicates = {}, {}, defaultdict(set)
    overlaps_checked = 0
    for index, record in enumerate(records):
        paths = [root / record[role] for role in ("image", "mask")]
        before = [(path.stat().st_size, path.stat().st_mtime_ns) for path in paths]
        for role, path in zip(("image", "mask"), paths):
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            file_hashes[record[role]] = digest
            record[role + "_sha256"] = digest
        rgb = _read_array(paths[0], "RGB", record["size"])
        raw = _read_array(paths[1], "L", record["size"])
        mapped = remap_mask(raw)
        record["raw_counts"] = target_counts(mapped)
        valid = ownership_mask(record)
        record["owned_counts"] = target_counts(mapped[valid].reshape(1, -1))
        digest = hashlib.sha256(f"RGB:{record['size']}:".encode() + rgb.tobytes()).hexdigest()
        record["decoded_image_sha256"] = digest
        duplicates[digest].add(record["scene"])
        for pair, (a, b, c, d) in intersections[index]:
            x0, y0 = record["box"][:2]
            ys, xs = slice(b - y0, d - y0), slice(a - x0, c - x0)
            fingerprints = (hashlib.sha256(rgb[ys, xs].tobytes()).hexdigest(),
                            hashlib.sha256(raw[ys, xs].tobytes()).hexdigest())
            if pair in overlap_hashes:
                if overlap_hashes.pop(pair) != fingerprints:
                    raise ValueError(f"Overlapping source RGB/mask pixels disagree: {records[pair[0]]['image']}, {records[pair[1]]['image']}")
                overlaps_checked += 1
            else:
                overlap_hashes[pair] = fingerprints
        after = [(path.stat().st_size, path.stat().st_mtime_ns) for path in paths]
        if before != after:
            raise ValueError(f"Source files changed while reading {record['image']}")
        if progress and (index + 1) % 250 == 0:
            progress(f"Inspected {index + 1:,}/{len(records):,} pairs")
    fingerprint = hashlib.sha256()
    for relative in sorted(file_hashes, key=lambda path: (path.split('/')[1], 0 if path.startswith('img_dir/') else 1, path)):
        fingerprint.update((relative + ":" + file_hashes[relative] + "\n").encode())
    return {
        "audit_content_fingerprint_sha256": fingerprint.hexdigest(),
        "overlapping_crop_pairs_checked": overlaps_checked,
        "overlap_rgb_and_masks_consistent": True,
        "duplicate_scene_groups": sorted([sorted(scenes) for scenes in duplicates.values() if len(scenes) > 1]),
    }


def summarize_manifest(manifest):
    summary = {}
    for partition in (*PARTITIONS, "excluded"):
        records = [r for r in manifest["records"] if r["partition"] == partition]
        raw = np.sum([r["raw_counts"] for r in records], axis=0, dtype=np.int64) if records else np.zeros(4, dtype=np.int64)
        owned = np.sum([r["owned_counts"] for r in records], axis=0, dtype=np.int64) if records else np.zeros(4, dtype=np.int64)
        total = int(owned.sum())
        summary[partition] = {
            "scenes": sorted({r["scene"] for r in records}), "scene_count": len({r["scene"] for r in records}),
            "original_pairs": len(records), "raw_target_counts": raw.tolist(), "owned_target_counts": owned.tolist(),
            "owned_ignored_percent": float(100 * owned[3] / total) if total else 0,
            "full_grid_virtual_patches": sum((r["size"][0] // 128) * (r["size"][1] // 128) for r in records),
            "owned_grid_virtual_patches": sum(len(evaluation_coordinates(r)) for r in records),
            "supervised_source_pairs": sum(any(r["raw_counts"][:3]) for r in records),
        }
    return summary


def prepare_manifest(dataset_root, audit_path, contract_path, progress=None):
    root = Path(dataset_root).resolve()
    contract = load_contract(contract_path)
    audit = json.loads(Path(audit_path).read_text(encoding="utf-8"))
    if (audit.get("issues") or not audit["coverage"]["all_files_attempted"]
            or audit["coverage"]["files_decoded"] != audit["coverage"]["raster_files_found"]):
        raise ValueError("A successful full dataset audit is required")
    revisions = audit["download_provenance"]["revision_counts"]
    if set(revisions) != {contract["dataset_revision"]}:
        raise ValueError("The audit is not for the dataset revision covered by this label contract")
    records = _inventory(root)
    assign_ownership(records)
    inspected = inspect_sources(root, records, progress)
    if inspected["audit_content_fingerprint_sha256"] != audit["coverage"]["content_fingerprint_sha256"]:
        raise ValueError("Source content differs from the completed audit; stop and audit the changed dataset")
    scenes = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    for record in records:
        scenes[record["scene"]] += record["owned_counts"]
    assignments, methodology = choose_scene_split({scene: counts.tolist() for scene, counts in scenes.items()},
                                                  inspected["duplicate_scene_groups"])
    for record in records:
        record["partition"] = assignments[record["scene"]]
    manifest = {
        "schema_version": 1, "label_contract": CONTRACT_ID,
        "label_contract_sha256": hashlib.sha256(Path(contract_path).read_bytes()).hexdigest(),
        "target_classes": list(CLASS_NAMES), "mapping": {str(k): v for k, v in CLASS_MAPPING.items()},
        "ignore_index": 255, "patch_size": 128, "training_seed": 42,
        "source_audit_sha256": hashlib.sha256(Path(audit_path).read_bytes()).hexdigest(),
        "source_validation": inspected,
        "scene_assignments": assignments, "duplicate_scene_groups": inspected["duplicate_scene_groups"],
        "split_methodology": methodology,
        "ownership": "first source crop ordered by scene,y0,x0,path owns each source pixel; evaluation masks all other coverage with 255",
        "records": records,
    }
    manifest["summary"] = summarize_manifest(manifest)
    return manifest


def render_preparation_report(manifest):
    summary = manifest["summary"]
    lines = ["# Data preparation", "", "Status: source loading contract verified; manifests and lazy CPU datasets implemented.", "",
             "## Label contract", "",
             "The publisher configures MMSegmentation ISPRSDataset and reduce_zero_label=True.",
             "Versioned ISPRSDataset metadata names the reduced indices 0..5; the loader subtracts one from raw IDs 1..6.",
             "This resolves the Phase 1A uncertainty using the published loading contract, not grayscale appearance.",
             "See [verified evidence and source hashes](../configs/data/label_contract.json).", "",
             "| Raw ID | Source class | Target ID | Target class |", "| ---: | --- | ---: | --- |"]
    for raw, name in enumerate(SOURCE_CLASSES, 1):
        target = CLASS_MAPPING[raw]
        lines.append(f"| {raw} | {name} | {target} | {CLASS_NAMES[target] if target < 3 else 'Ignored'} |")
    lines += ["", "Source zero and already-ignored 255 are also ignored; other unexpected IDs fail.",
              "Impervious surfaces are a proxy for roads **and other paved surfaces**, not a roads-only annotation.",
              "Exactly three model channels remain: Buildings #2776D2, Vegetation #28A65A, Roads/paved #888F99.",
              "There is one int64 class-ID mask per RGB crop; 255 is excluded from loss/metrics, not a fourth class.", "",
              "## Chosen scene split", "",
              "| Partition | Scenes | Original pairs | Full 128 grid | Owned 128 grid | Owned ignored % |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for part, group in summary.items():
        lines.append(f"| {part} | {group['scene_count']} | {group['original_pairs']:,} | {group['full_grid_virtual_patches']:,} | "
                     f"{group['owned_grid_virtual_patches']:,} | {group['owned_ignored_percent']:.6f} |")
    method = manifest["split_methodology"]
    lines += ["", f"Selection rule: `{method['rule']}`. Valid candidates compared: {method['candidate_count']}.",
              f"Selection priorities: {', '.join(method['selection_priority'])}.",
              "Owned grid counts for Train and excluded scenes are theoretical; only Val/Test use that grid.",
              "The preferred 24/7/7 allocation is relaxed to retain explicit scene buffer bands.",
              "Every source scene belongs to one partition, including its overlapping edge crops.",
              "Excluded scenes stay on disk and in the manifest but are not loaded into Train/Val/Test.",
              "No active partitions have edge- or corner-adjacent scene IDs. Cross-scene identical decoded imagery is also constrained.",
              "The six old train/val boundaries are superseded by the new documented blocks and exclusions.",
              "All crop-intersection RGB pixels and annotations were checked for equality before assigning pixel ownership.",
              "**Geographic independence is not proven.** Grid relations are documented by ISPRS, but no local world coordinates",
              "or verified metric separation distances are available. The buffer is a scene-grid exclusion, not a claimed metre distance.", ""]
    for part, group in summary.items():
        lines.append(f"- {part}: {', '.join(group['scenes'])}.")
    lines += ["", "## Class frequencies", "",
              "Counts below are unique owned source pixels, before stochastic training crop selection.",
              "Full original-patch frequencies, including overlap, are also retained in the JSON summary.",
              "These are split-design statistics, not model performance. Freeze this manifest before future model work;",
              "do not reuse the test partition for architecture, checkpoint or hyperparameter choices.", "",
              "| Partition | Buildings | Vegetation | Roads/paved | Ignored |", "| --- | ---: | ---: | ---: | ---: |"]
    for part, group in summary.items():
        lines.append(f"| {part} | " + " | ".join(f"{count:,}" for count in group["owned_target_counts"]) + " |")
    lines += ["", "## Cropping, normalization and augmentation", "",
              "Originals remain unchanged. No resized or duplicate dataset is written.",
              f"Train defaults to **{summary['train']['supervised_source_pairs']:,} random crops per epoch**, one per supervised original pair.",
              "Use set_train_epoch(loaders, epoch) before every training iterator. Crops and flips/quarter-turn rotations",
              "are derived from seed, epoch, virtual index and source path, independently of worker scheduling.",
              "Training retries all-ignored random crops then searches the deterministic 128 grid. Entirely ignored sources are excluded.",
              "Val/Test use the fixed 4x4 grid for each 512 source; wholly unowned grid tiles are omitted.",
              "Non-owner overlap pixels become 255 in the GT only. This counts each scene-coordinate pixel once in metrics.",
              "All-ignored evaluation crops remain valid inputs; safe_cross_entropy returns zero for their loss.",
              "Metric denominators must count only target != 255; do not average patch accuracies or losses without weighting by valid pixels.",
              "No arbitrary-angle rotation or interpolation is used. Each flip/90-degree rotation affects RGB and GT identically, Train only.",
              "RGB uint8 -> float32 /255 -> channel normalization mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225).",
              "Pillow reads RGB explicitly; no OpenCV/BGR conversion occurs. GT stays integer and is never normalized.",
              "The same deterministic normalization applies to all splits and is exported as normalize_rgb for future consumers.", "",
              "## Loading and reproducibility", "",
              "Defaults: batch_size=1, num_workers=0, pin_memory=False, persistent_workers=False; at most two source pairs cached per worker.",
              "Train shuffles; Val/Test do not. Increase workers/batch size only after measuring RAM. Windows multiworker entry points need a main guard.",
              "Expected batches: images float32 [N,3,128,128], masks int64 [N,128,128], IDs {0,1,2,255}.",
              "CPU torch/torchvision versions are pinned in requirements-data.txt. No model is instantiated and no weights are downloaded.",
              "The manifest stores source paths, scene assignments, geometry, ownership, checksums, candidate scores and class counts.",
              "Source content must match the completed full audit fingerprint before this manifest is written.", "",
              "```python", "from data_pipeline import build_dataloaders, set_train_epoch, safe_cross_entropy",
              "loaders = build_dataloaders('dataset/Potsdam_Dataset/potsdamRGB', 'configs/data/splits.json')",
              "set_train_epoch(loaders, 0)", "images, masks = next(iter(loaders['train']))", "```", "",
              "This example only loads data. A future training script may use safe_cross_entropy(logits, masks);",
              "no model, optimization, inference, antenna maps, or training loop is implemented here.", ""]
    return "\n".join(lines)
