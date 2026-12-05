"""Synthetic fixtures validate preparation without Potsdam, model weights or GPU."""

import copy
import json
import math

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import RandomSampler, SequentialSampler

from data_pipeline import (
    PotsdamDataset,
    build_dataloaders,
    safe_cross_entropy,
    set_train_epoch,
)
from data_pipeline.dataset import augment_pair, normalize_rgb, read_manifest
from data_pipeline.labels import (
    CLASS_COLORS,
    CLASS_MAPPING,
    CONTRACT_ID,
    IMAGENET_MEAN,
    IMAGENET_STD,
    remap_mask,
    target_counts,
)
from data_pipeline.manifest import inspect_sources, load_contract, prepare_manifest
from data_pipeline.splits import (
    assign_ownership,
    choose_scene_split,
    evaluation_coordinates,
    ownership_mask,
    subtract_rectangle,
    validate_scene_isolation,
)
from data_pipeline.visualize import colorize_mask, save_example


def add_pair(root, scene, partition, *, box=(0, 0, 256, 256), raw=None):
    width, height = box[2] - box[0], box[3] - box[1]
    yy, xx = np.indices((height, width))
    if raw is None:
        raw = (1 + (xx // 19 + yy // 23) % 6).astype(np.uint8)
    rgb = np.stack((raw, xx % 256, yy % 256), axis=-1).astype(np.uint8)
    name = scene + "_" + "_".join(map(str, box)) + ".png"
    image, mask = root / "img_dir" / name, root / "ann_dir" / name
    image.parent.mkdir(parents=True, exist_ok=True)
    mask.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(image)
    Image.fromarray(raw).save(mask)
    return {"image": image.relative_to(root).as_posix(), "mask": mask.relative_to(root).as_posix(),
            "scene": scene, "partition": partition, "box": list(box), "size": [width, height],
            "raw_counts": target_counts(remap_mask(raw))}


def write_manifest(root, records):
    assign_ownership(records)
    for record in records:
        with Image.open(root / record["mask"]) as image:
            target = remap_mask(np.array(image))
        record["owned_counts"] = target_counts(target[ownership_mask(record)].reshape(1, -1))
    manifest = {"schema_version": 1, "label_contract": CONTRACT_ID, "mapping": {str(k): v for k, v in CLASS_MAPPING.items()},
                "ignore_index": 255, "patch_size": 128, "scene_assignments": {r["scene"]: r["partition"] for r in records},
                "duplicate_scene_groups": [], "records": records}
    path = root.parent / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path, manifest


@pytest.fixture
def synthetic(tmp_path):
    root = tmp_path / "data"
    records = [add_pair(root, "1_1", "train"), add_pair(root, "1_3", "val"), add_pair(root, "3_3", "test")]
    path, manifest = write_manifest(root, records)
    return root, path, manifest


def test_exact_three_class_mapping_and_no_input_mutation():
    raw = np.array([[1, 2, 3, 4, 5, 6, 0, 255]], dtype=np.uint8)
    before = raw.copy()
    mapped = remap_mask(raw)
    assert mapped.tolist() == [[2, 0, 1, 1, 255, 255, 255, 255]]
    assert np.array_equal(before, raw)
    assert mapped.dtype == np.int64
    assert set(np.unique(mapped)) == {0, 1, 2, 255}


@pytest.mark.parametrize("raw", [np.array([[7]]), np.array([[-1]]), np.array([[256]]),
                                 np.array([[1.0]]), np.zeros((1, 1, 3), dtype=np.uint8), np.empty((0, 0), dtype=np.uint8)])
def test_invalid_source_encodings_fail(raw):
    with pytest.raises(ValueError):
        remap_mask(raw)


def test_imagenet_normalization_channel_order_and_dtype():
    rgb = np.full((128, 128, 3), (0, 128, 255), dtype=np.uint8)
    tensor = normalize_rgb(rgb)
    expected = (torch.tensor([0.0, 128 / 255, 1.0]) - torch.tensor(IMAGENET_MEAN)) / torch.tensor(IMAGENET_STD)
    assert tensor.shape == (3, 128, 128) and tensor.dtype == torch.float32
    assert torch.allclose(tensor[:, 0, 0], expected)
    with pytest.raises(ValueError, match="uint8 RGB"):
        normalize_rgb(rgb.astype(np.float32))


@pytest.mark.parametrize("horizontal", [False, True])
@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("quarter_turns", [0, 1, 2, 3])
def test_every_allowed_augmentation_preserves_pixel_alignment(horizontal, vertical, quarter_turns):
    mask = np.arange(16).reshape(4, 4)
    rgb = np.repeat(mask[:, :, None], 3, axis=2)
    image, labels = augment_pair(rgb, mask, horizontal=horizontal, vertical=vertical, quarter_turns=quarter_turns)
    assert np.array_equal(image[:, :, 0], labels)
    assert set(np.unique(labels)) == set(np.unique(mask))
    assert image.flags.c_contiguous and labels.flags.c_contiguous


def test_train_random_crops_reproduce_change_over_epochs_and_stay_aligned(synthetic):
    root, path, _ = synthetic
    first = PotsdamDataset(root, path, "train", seed=17)
    second = PotsdamDataset(root, path, "train", seed=17)
    rgb, mask, metadata = first.raw_sample(0)
    assert rgb.shape == (128, 128, 3) and mask.shape == (128, 128)
    assert np.array_equal(remap_mask(rgb[:, :, 0]), mask)
    assert all(np.array_equal(a, b) for a, b in zip(first[0], second[0]))
    first.set_epoch(2)
    second.set_epoch(2)
    changed = first.raw_sample(0)
    assert changed[2] != metadata
    assert np.array_equal(remap_mask(changed[0][:, :, 0]), changed[1])
    assert all(torch.equal(a, b) for a, b in zip(first[0], second[0]))


@pytest.mark.parametrize("partition", ["val", "test"])
def test_evaluation_is_fixed_grid_without_augmentation(synthetic, partition):
    root, path, _ = synthetic
    dataset = PotsdamDataset(root, path, partition, augment=True)
    assert len(dataset) == 4
    assert [dataset.raw_sample(i)[2]["xy"] for i in range(4)] == [[0, 0], [128, 0], [0, 128], [128, 128]]
    before = dataset[0]
    dataset.set_epoch(100)
    assert all(torch.equal(a, b) for a, b in zip(before, dataset[0]))
    rgb, labels, metadata = dataset.raw_sample(0)
    assert np.array_equal(remap_mask(rgb[:, :, 0]), labels)
    assert not any(metadata["geometry"].values())


def test_loaders_shapes_dtypes_shuffle_and_seed(synthetic):
    root, path, _ = synthetic
    one, two = build_dataloaders(root, path, batch_size=2), build_dataloaders(root, path, batch_size=2)
    assert isinstance(one["train"].sampler, RandomSampler)
    assert isinstance(one["val"].sampler, SequentialSampler) and isinstance(one["test"].sampler, SequentialSampler)
    assert one["train"].num_workers == 0 and not one["train"].persistent_workers
    set_train_epoch(one, 3)
    set_train_epoch(two, 3)
    assert all(torch.equal(a, b) for a, b in zip(next(iter(one["train"])), next(iter(two["train"]))))
    for loader in one.values():
        images, masks = next(iter(loader))
        assert images.shape[1:] == (3, 128, 128) and images.dtype == torch.float32
        assert masks.shape[1:] == (128, 128) and masks.dtype == torch.int64
        assert set(masks.unique().tolist()) <= {0, 1, 2, 255}


def test_one_spawned_worker_matches_zero_workers(synthetic):
    root, path, _ = synthetic
    zero = build_dataloaders(root, path, num_workers=0)
    one = build_dataloaders(root, path, num_workers=1)
    set_train_epoch(zero, 2)
    set_train_epoch(one, 2)
    assert all(torch.equal(a, b) for a, b in zip(next(iter(zero["train"])), next(iter(one["train"]))))


def test_train_fallback_finds_sparse_supervision_and_excludes_empty_sources(tmp_path):
    root = tmp_path / "data"
    sparse = np.full((256, 256), 5, dtype=np.uint8)
    sparse[-1, -1] = 2
    records = [add_pair(root, "1_1", "train", raw=sparse),
               add_pair(root, "1_1", "train", box=(256, 0, 512, 256), raw=np.full((256, 256), 6, dtype=np.uint8))]
    path, _ = write_manifest(root, records)
    dataset = PotsdamDataset(root, path, "train")
    assert len(dataset) == 1 and len(dataset.excluded_all_ignored) == 1
    assert torch.any(dataset[0][1] != 255)
    records[0]["raw_counts"] = [0, 0, 0, 256 * 256]
    path, _ = write_manifest(root, records)
    with pytest.raises(ValueError, match="No supervised"):
        PotsdamDataset(root, path, "train")


def test_all_ignored_evaluation_loss_is_finite_and_three_channels_only():
    logits = torch.zeros((1, 3, 128, 128), requires_grad=True)
    target = torch.full((1, 128, 128), 255, dtype=torch.long)
    loss = safe_cross_entropy(logits, target)
    assert torch.isfinite(loss) and loss.item() == 0 and loss.requires_grad
    target[0, 0, 0] = 1
    assert safe_cross_entropy(logits, target).item() == pytest.approx(math.log(3))
    with pytest.raises(ValueError, match="three-channel"):
        safe_cross_entropy(torch.zeros((1, 4, 128, 128)), target)


def test_owned_eval_pixels_are_counted_exactly_once(tmp_path):
    root = tmp_path / "data"
    records = [add_pair(root, "1_1", "val", box=(0, 0, 256, 256)),
               add_pair(root, "1_1", "val", box=(128, 0, 384, 256))]
    path, manifest = write_manifest(root, records)
    dataset = PotsdamDataset(root, path, "val")
    assert len(dataset) == 6  # Four first-crop tiles + two uniquely owned later tiles.
    seen = np.zeros((256, 384), dtype=np.uint8)
    for record in manifest["records"]:
        valid = ownership_mask(record)
        for x, y in evaluation_coordinates(record):
            x0, y0 = record["box"][:2]
            seen[y0 + y:y0 + y + 128, x0 + x:x0 + x + 128] += valid[y:y + 128, x:x + 128]
    assert np.all(seen == 1)
    assert sum(ownership_mask(r).sum() for r in records) == 256 * 384
    assert subtract_rectangle((0, 0, 2, 2), (0, 0, 2, 2)) == []


def test_geographic_scene_blocks_reproduce_and_isolate():
    counts = {f"{row}_{column}": [100, 200, 300, 10] for row in range(1, 7) for column in range(1, 7)}
    first, details = choose_scene_split(counts)
    second, _ = choose_scene_split(dict(reversed(list(counts.items()))))
    assert first == second and set(first.values()) == {"train", "val", "test", "excluded"}
    validate_scene_isolation(first)
    assert details["geographic_independence_proven"] is False and details["candidate_count"] > 0
    with pytest.raises(ValueError, match="neighbouring"):
        validate_scene_isolation({"1_1": "train", "1_2": "val"})
    with pytest.raises(ValueError, match="Identical"):
        validate_scene_isolation({"1_1": "train", "3_3": "test"}, [["1_1", "3_3"]])
    with pytest.raises(ValueError, match="No scene-block"):
        choose_scene_split({"1_1": [100, 0, 0, 0]})


def test_partial_owned_tiles_use_ignore_and_keep_all_unique_pixels(tmp_path):
    root = tmp_path / "data"
    raw = np.full((512, 512), 2, dtype=np.uint8)
    records = [add_pair(root, "1_1", "val", box=(0, 0, 512, 512), raw=raw),
               add_pair(root, "1_1", "val", box=(368, 0, 880, 512), raw=raw)]
    path, _ = write_manifest(root, records)
    dataset = PotsdamDataset(root, path, "val")
    assert len(dataset) == 28
    _, target, metadata = dataset.raw_sample(16)
    assert metadata["xy"] == [128, 0]
    assert np.all(target[:, :16] == 255) and np.all(target[:, 16:] == 0)
    valid_pixels = sum(int((dataset[i][1] != 255).sum()) for i in range(len(dataset)))
    assert valid_pixels == 880 * 512


def test_manifest_rejects_scene_leakage_unknown_contract_and_duplicates(synthetic):
    _, path, manifest = synthetic
    broken = copy.deepcopy(manifest)
    broken["records"][1]["partition"] = "train"
    path.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="crosses"):
        read_manifest(path)
    broken = copy.deepcopy(manifest)
    broken["label_contract"] = "unverified"
    path.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="unverified"):
        read_manifest(path)
    broken = copy.deepcopy(manifest)
    broken["records"].append(broken["records"][0])
    path.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="Duplicate"):
        read_manifest(path)
    broken = copy.deepcopy(manifest)
    broken["records"][0]["owned_rectangles"] = [[0, 0, 128, 128]]
    path.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="ownership"):
        read_manifest(path)
    with pytest.raises(ValueError):
        PotsdamDataset(synthetic[0], broken, "train")


@pytest.mark.parametrize("failure", ["missing", "corrupt", "invalid_id", "wrong_mode", "wrong_size"])
def test_missing_corrupt_or_invalid_files_fail_clearly(synthetic, failure):
    root, path, manifest = synthetic
    mask = root / manifest["records"][0]["mask"]
    if failure == "missing":
        mask.unlink()
    elif failure == "corrupt":
        mask.write_bytes(b"not a PNG")
    else:
        image = Image.new("RGB" if failure == "wrong_mode" else "L", (128, 128) if failure == "wrong_size" else (256, 256), 7)
        image.save(mask)
    with pytest.raises(ValueError, match="Cannot load paired"):
        PotsdamDataset(root, path, "train")[0]


def test_contract_and_source_audit_are_required(tmp_path):
    contract = load_contract("configs/data/label_contract.json")
    assert contract["raw_classes"]["3"] == "low_vegetation"
    assert contract["raw_classes"]["4"] == "tree"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**contract, "status": "unverified"}))
    with pytest.raises(ValueError, match="unverified"):
        load_contract(bad)
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"issues": ["bad"]}))
    with pytest.raises(ValueError, match="full dataset audit"):
        prepare_manifest(tmp_path, audit, "configs/data/label_contract.json")


def test_overlapping_rgb_or_annotations_must_agree(tmp_path):
    # The helper intentionally creates conflicting local coordinate patterns.
    records = [add_pair(tmp_path, "1_1", "train", box=(0, 0, 256, 256)),
               add_pair(tmp_path, "1_1", "train", box=(128, 0, 384, 256))]
    assign_ownership(records)
    with pytest.raises(ValueError, match="Overlapping source"):
        inspect_sources(tmp_path, records)


def test_only_three_colors_and_ignored_gt_transparency(synthetic, tmp_path):
    rgba = colorize_mask(np.array([[0, 1, 2, 255]], dtype=np.int64))
    assert rgba[0, :3, :3].tolist() == [list(color) for color in CLASS_COLORS]
    assert rgba[0, :, 3].tolist() == [255, 255, 255, 0]
    with pytest.raises(ValueError):
        colorize_mask(np.array([[3]]))
    root, path, _ = synthetic
    destination = tmp_path / "example.png"
    save_example(PotsdamDataset(root, path, "val"), destination)
    with Image.open(destination) as image:
        assert image.size == (384, 150) and image.mode == "RGBA"


def test_cache_is_bounded_and_no_pixel_arrays_are_preloaded(tmp_path):
    root = tmp_path / "data"
    records = [add_pair(root, "1_1", "train", box=(i * 256, 0, (i + 1) * 256, 256)) for i in range(4)]
    path, _ = write_manifest(root, records)
    dataset = PotsdamDataset(root, path, "train", cache_size=2)
    assert not dataset._cache
    for i in range(4):
        dataset[i]
        assert len(dataset._cache) <= 2


def test_cpu_torchvision_pair_imports_without_any_model():
    import torchvision

    assert torch.version.cuda is None
    assert "+cpu" in torch.__version__ and "+cpu" in torchvision.__version__


def test_full_synthetic_preparation_is_reproducible_and_rejects_stale_audit(tmp_path):
    import hashlib

    from scripts.audit_dataset import audit_dataset

    root = tmp_path / "synthetic_potsdam"
    contract = load_contract("configs/data/label_contract.json")
    for row in range(1, 7):
        for column in range(1, 7):
            yy, xx = np.indices((128, 128))
            mask = (1 + (xx // 11 + yy // 13) % 6).astype(np.uint8)
            rgb = np.stack((mask, np.full_like(mask, row * 10), np.full_like(mask, column * 10)), axis=-1)
            name = f"{row}_{column}_0_0_128_128.png"
            for role, array in (("img_dir", rgb), ("ann_dir", mask)):
                path = root / role / "original" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(array).save(path)
                metadata = root.parent / ".cache/huggingface/download" / root.name / (path.relative_to(root).as_posix() + ".metadata")
                metadata.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                metadata.write_text(f"{contract['dataset_revision']}\n{digest}\n0\n")
    audit = audit_dataset(root)
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(audit))
    first = prepare_manifest(root, audit_path, "configs/data/label_contract.json")
    second = prepare_manifest(root, audit_path, "configs/data/label_contract.json")
    assert first == second
    assert len(first["records"]) == 36
    assert first["source_validation"]["audit_content_fingerprint_sha256"] == audit["coverage"]["content_fingerprint_sha256"]
    assert set(first["scene_assignments"].values()) == {"train", "val", "test", "excluded"}
    for group in first["summary"].values():
        assert sum(group["owned_target_counts"]) == group["original_pairs"] * 128 * 128
    image = next((root / "img_dir/original").glob("*.png"))
    with Image.open(image) as source:
        changed = np.array(source)
    changed[0, 0, 1] ^= 1
    Image.fromarray(changed).save(image)
    with pytest.raises(ValueError, match="differs from the completed audit"):
        prepare_manifest(root, audit_path, "configs/data/label_contract.json")


def test_all_ignored_evaluation_crop_is_preserved_without_nan_loss(tmp_path):
    root = tmp_path / "data"
    record = add_pair(root, "1_1", "val", raw=np.full((256, 256), 5, dtype=np.uint8))
    path, _ = write_manifest(root, [record])
    image, target = PotsdamDataset(root, path, "val")[0]
    assert image.shape == (3, 128, 128) and torch.all(target == 255)
    assert safe_cross_entropy(torch.zeros((1, 3, 128, 128)), target.unsqueeze(0)).item() == 0


def test_visualization_cannot_overwrite_original_rgb(synthetic):
    root, path, manifest = synthetic
    original = root / manifest["records"][1]["image"]
    before = original.read_bytes()
    with pytest.raises(ValueError, match="outside original"):
        save_example(PotsdamDataset(root, path, "val"), original)
    assert original.read_bytes() == before


def test_representative_preview_is_bounded_and_prefers_class_diversity():
    from scripts.smoke_data import representative_index

    class PreviewDataset:
        calls = []

        def __len__(self):
            return 1000

        def raw_sample(self, index):
            self.calls.append(index)
            values = [0, 1, 2, 255] if index == 999 else [1, 255]
            return None, np.array([values]), None

    data = PreviewDataset()
    assert representative_index(data, max_candidates=3) == 999
    assert data.calls == [0, 499, 999]
    with pytest.raises(ValueError):
        representative_index(data, max_candidates=0)


def test_v21_photometry_changes_only_training_rgb(synthetic):
    from data_pipeline.optimized import loaders

    root, path, _ = synthetic
    cfg = dict(dataset_root=root, manifest=path, seed=42, batch_size=32,
               microbatch_size=2, num_workers=0, monitor_crops=1)
    data = loaders(cfg)
    assert set(data) == {"train", "val", "monitor"}
    original = PotsdamDataset(root, path, "train", seed=42)
    for epoch in (0, 1, 7):
        original.set_epoch(epoch)
        set_train_epoch(data, epoch)
        expected, mask, location = original.raw_sample(0)
        rgb, target, meta = data["train"].dataset.raw_sample(0)
        assert meta == location and np.array_equal(target, mask)
        assert not np.array_equal(rgb, expected)
        assert torch.equal(data["train"].dataset[0][0], normalize_rgb(rgb))
    for part, fixed in (("monitor", PotsdamDataset(root, path, "train", augment=False)),
                        ("val", PotsdamDataset(root, path, "val"))):
        assert all(torch.equal(a, b) for a, b in zip(fixed[0], data[part].dataset[0]))
