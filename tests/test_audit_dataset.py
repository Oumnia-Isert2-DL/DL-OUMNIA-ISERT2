"""Synthetic audits only: no Potsdam data, weights, GPU, or network."""

import hashlib
import json

import pytest
from PIL import Image

from scripts.audit_dataset import (
    audit_dataset,
    main,
    overlap_area,
    parse_crop,
    rectangle_union_area,
    render_markdown,
    validate_output_paths,
)


def save_pair(root, split="train", name="1_1_0_0_2_2.png", *, mode="L", values=(0, 1, 1, 2)):
    image_path = root / "img_dir" / split / name
    mask_path = root / "ann_dir" / split / name
    image_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (2, 2), (10, 20, 30)).save(image_path)
    mask = Image.new(mode, (2, 2))
    mask.putdata(values)
    if mode == "P":
        palette = [0] * 768
        palette[3:6] = [255, 0, 0]
        palette[6:9] = [0, 255, 0]
        mask.putpalette(palette)
        mask.save(mask_path, transparency=1)
    else:
        mask.save(mask_path)
    return image_path, mask_path


def test_complete_grayscale_audit_is_read_only(tmp_path):
    root = tmp_path / "data"
    save_pair(root)
    before = {str(p): (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*.png")}
    report = audit_dataset(root)
    assert report["issues"] == []
    assert report["coverage"]["files_decoded"] == 2
    assert report["coverage"]["raster_pixels_decoded"] == 8
    assert report["coverage"]["mask_pixels_counted"] == 4
    assert report["pairing"]["train"]["pairs_dimension_checked"] == 1
    assert report["groups"]["ann_dir/train"]["annotations"]["stored_values_by_mode"] == {"L": {"0": 1, "1": 2, "2": 1}}
    assert report["groups"]["img_dir/train"]["channel_counts"] == {"3": 1}
    assert {str(p): (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*.png")} == before


def test_palette_indices_are_separate_from_display_colors(tmp_path):
    save_pair(tmp_path, mode="P", values=(1, 1, 2, 2))
    group = audit_dataset(tmp_path)["groups"]["ann_dir/train"]
    assert group["modes"] == {"P": 1}
    assert group["annotations"]["stored_values_by_mode"] == {"P": {"1": 2, "2": 2}}
    assert group["annotations"]["palette_display_colors"] == [
        {"stored_index": 1, "rgb": [255, 0, 0], "pixels": 2},
        {"stored_index": 2, "rgb": [0, 255, 0], "pixels": 2},
    ]
    assert group["examples"][0]["transparency"] == 1


@pytest.mark.parametrize("mode,color", [("RGB", (255, 0, 0)), ("RGBA", (255, 0, 0, 128))])
def test_color_masks_count_complete_tuples(tmp_path, mode, color):
    save_pair(tmp_path, mode=mode, values=[color] * 4)
    group = audit_dataset(tmp_path)["groups"]["ann_dir/train"]
    assert group["annotations"]["stored_values_by_mode"] == {
        mode: {json.dumps(color, separators=(",", ":")): 4}
    }


def test_16_bit_ids_are_not_truncated_to_8_bits(tmp_path):
    save_pair(tmp_path, mode="I;16", values=(0, 256, 1000, 65535))
    report = audit_dataset(tmp_path)
    assert report["issues"] == []
    values = report["groups"]["ann_dir/train"]["annotations"]["stored_values_by_mode"]
    assert next(iter(values.values())) == {"0": 1, "256": 1, "1000": 1, "65535": 1}


@pytest.mark.parametrize("failure", ["lfs", "corrupt", "truncated"])
def test_bad_files_are_reported_and_not_pulled(tmp_path, failure):
    _, mask = save_pair(tmp_path)
    if failure == "lfs":
        mask.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:" + "0" * 64 + "\nsize 100\n")
    elif failure == "corrupt":
        mask.write_bytes(b"not a raster")
    else:
        mask.write_bytes(mask.read_bytes()[:-15])
    before = mask.read_bytes()
    report = audit_dataset(tmp_path)
    assert report["coverage"]["files_attempted"] == 2
    assert report["coverage"]["files_decoded"] == 1
    assert report["coverage"]["mask_pixels_counted"] == 0
    assert report["pairing"]["train"]["pairs_not_dimension_checked"] == 1
    assert report["issues"][0]["kind"] == ("lfs_pointer" if failure == "lfs" else "unreadable")
    assert mask.read_bytes() == before


def test_missing_files_ambiguous_stems_and_dimensions(tmp_path):
    image, mask = save_pair(tmp_path)
    Image.new("L", (1, 2)).save(mask)
    # An extra image with no mask and an extra mask with no image.
    image.with_name("extra.png").write_bytes(image.read_bytes())
    mask.with_name("orphan.png").write_bytes(mask.read_bytes())
    result = audit_dataset(tmp_path)
    pairing = result["pairing"]["train"]
    assert pairing["missing_masks"] == ["extra"]
    assert pairing["missing_images"] == ["orphan"]
    assert pairing["dimension_mismatches"] == 1
    Image.new("RGB", (2, 2)).save(image.with_suffix(".jpg"))
    result = audit_dataset(tmp_path)
    assert result["pairing"]["train"]["ambiguous_stems"] == [image.stem]
    assert result["pairing"]["train"]["filename_pairs"] == 0


def test_pairing_allows_different_extensions(tmp_path):
    image, _ = save_pair(tmp_path)
    with Image.open(image) as source:
        source.save(image.with_suffix(".jpg"))
    image.unlink()
    result = audit_dataset(tmp_path)
    assert result["issues"] == []
    assert result["pairing"]["train"]["filename_pairs"] == 1


def test_missing_role_and_empty_directories(tmp_path):
    image, mask = save_pair(tmp_path)
    mask.unlink()
    mask.parent.rmdir()
    result = audit_dataset(tmp_path)
    assert {issue["kind"] for issue in result["issues"]} == {"missing_directory", "missing_mask"}
    image.unlink()
    result = audit_dataset(tmp_path)
    assert any(issue["kind"] == "empty_raster_directory" for issue in result["issues"])


def test_sampling_is_labelled_and_denominators_are_exact(tmp_path):
    save_pair(tmp_path)
    save_pair(tmp_path, name="1_1_2_0_4_2.png", values=(9, 9, 9, 9))
    result = audit_dataset(tmp_path, max_files_per_group=1)
    assert result["coverage"]["raster_files_found"] == 4
    assert result["coverage"]["files_attempted"] == 2
    assert result["coverage"]["mask_pixels_counted"] == 4
    assert result["coverage"]["all_files_attempted"] is False
    assert result["pairing"]["train"]["pairs_dimension_checked"] == 1
    assert result["spatial"]["files_with_recognized_crop_names"] == 2
    assert "All files attempted: **False**" in render_markdown(result)


def test_histogram_limits_do_not_claim_complete_statistics(tmp_path):
    save_pair(tmp_path)
    result = audit_dataset(tmp_path, max_unique_values=2)
    assert result["coverage"]["files_decoded"] == 2
    assert result["coverage"]["mask_pixels_counted"] == 0
    assert result["issues"][0]["kind"] == "histogram_limit"
    # Each mask has <= 2 values, but the combined group exceeds the bound.
    save_pair(tmp_path, values=(1, 1, 2, 2))
    save_pair(tmp_path, name="1_1_2_0_4_2.png", values=(3, 3, 4, 4))
    result = audit_dataset(tmp_path, max_unique_values=2)
    assert result["coverage"]["mask_pixels_counted"] == 4
    assert any(issue["kind"] == "histogram_limit" for issue in result["issues"])


def test_pixel_safety_limit(tmp_path):
    save_pair(tmp_path)
    result = audit_dataset(tmp_path, max_image_pixels=3)
    assert result["coverage"]["files_decoded"] == 0
    assert all(issue["kind"] == "unreadable" for issue in result["issues"])


def test_spatial_overlap_duplicates_and_neighbouring_scenes(tmp_path):
    save_pair(tmp_path, "train")
    save_pair(tmp_path, "val", name="1_1_1_0_3_2.png")
    save_pair(tmp_path, "val", name="1_2_0_0_2_2.png")
    spatial = audit_dataset(tmp_path)["spatial"]
    assert spatial["shared_scene_ids"] == ["1_1"]
    assert len(spatial["cross_split_coordinate_overlaps"]) == 1
    assert spatial["cross_split_coordinate_overlaps"][0]["overlap_pixels"] == 2
    assert len(spatial["cross_split_identical_decoded_images"]) == 1
    assert spatial["cross_split_adjacent_scene_ids"] == [["1_1", "1_2"]]
    assert spatial["repeated_coordinate_pixels"] == 2


def test_coordinate_union_counts_repeated_corner_pixels_once():
    boxes = [(0, 0, 2, 2), (1, 0, 3, 2), (0, 1, 2, 3), (1, 1, 3, 3)]
    assert rectangle_union_area(boxes) == 9
    assert rectangle_union_area([]) == 0
    assert overlap_area(boxes[0], boxes[3]) == 1
    assert parse_crop("2_10_5488_5488_6000_6000") == ("2_10", (5488, 5488, 6000, 6000))
    assert parse_crop("unknown") is None
    assert parse_crop("2_10_5_0_1_2") is None


def test_cached_download_checksum_validation(tmp_path):
    root = tmp_path / "potsdamRGB"
    image, _ = save_pair(root)
    metadata = tmp_path / ".cache/huggingface/download/potsdamRGB" / (image.relative_to(root).as_posix() + ".metadata")
    metadata.parent.mkdir(parents=True)
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    metadata.write_text(f"test-revision\n{digest}\n0\n")
    report = audit_dataset(root)
    assert report["download_provenance"] == {
        "revision_counts": {"test-revision": 1}, "sha256_comparisons": 1, "sha256_matches": 1,
    }
    metadata.write_text(f"test-revision\n{'0' * 64}\n0\n")
    assert any(issue["kind"] == "download_checksum_mismatch" for issue in audit_dataset(root)["issues"])


def test_output_paths_cannot_overwrite_original_data(tmp_path):
    _, mask = save_pair(tmp_path / "data")
    before = mask.read_bytes()
    with pytest.raises(ValueError, match="outside"):
        validate_output_paths(tmp_path / "data", [mask, tmp_path / "report.md"])
    with pytest.raises(ValueError, match="different"):
        validate_output_paths(tmp_path / "data", [tmp_path / "same", tmp_path / "same"])
    with pytest.raises(SystemExit) as error:
        main(["--dataset-root", str(tmp_path / "data"), "--json", str(mask), "--report", str(tmp_path / "report.md")])
    assert error.value.code == 2
    assert mask.read_bytes() == before


def test_cli_writes_reports_outside_data(tmp_path):
    root = tmp_path / "data"
    save_pair(root)
    json_path, markdown_path = tmp_path / "audit.json", tmp_path / "audit.md"
    assert main(["--dataset-root", str(root), "--json", str(json_path), "--report", str(markdown_path)]) == 0
    assert json.loads(json_path.read_text())["coverage"]["files_decoded"] == 2
    assert "Annotation encoding" in markdown_path.read_text()
    assert not (root / "docs").exists()


def test_reviewed_context_is_included_and_fingerprinted(tmp_path):
    root = tmp_path / "data"
    save_pair(root)
    context = tmp_path / "context.md"
    context.write_text("## Reviewed evidence\n\nNumeric semantics need confirmation.\n")
    report, details = tmp_path / "report.md", tmp_path / "report.json"
    assert main(["--dataset-root", str(root), "--report", str(report), "--json", str(details),
                 "--context", str(context)]) == 0
    assert "Reviewed evidence" in report.read_text()
    assert json.loads(details.read_text())["reviewed_context"]["sha256"] == hashlib.sha256(context.read_bytes()).hexdigest()


@pytest.mark.parametrize("options", [{"max_files_per_group": 0}, {"max_unique_values": 0}, {"max_image_pixels": 0}])
def test_invalid_limits_are_rejected(tmp_path, options):
    save_pair(tmp_path)
    with pytest.raises(ValueError):
        audit_dataset(tmp_path, **options)


def test_absent_root_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="Dataset root"):
        audit_dataset(tmp_path / "missing")


def test_unreadable_subdirectories_are_not_silently_skipped(tmp_path, monkeypatch):
    save_pair(tmp_path / "data")

    def blocked_walk(*args, **kwargs):
        kwargs["onerror"](PermissionError("Unreadable directory"))

    monkeypatch.setattr("scripts.audit_dataset.os.walk", blocked_walk)
    with pytest.raises(PermissionError, match="Unreadable"):
        audit_dataset(tmp_path / "data")
    with pytest.raises(SystemExit) as error:
        main(["--dataset-root", str(tmp_path / "data"),
              "--report", str(tmp_path / "report.md"), "--json", str(tmp_path / "report.json")])
    assert error.value.code == 2
    assert not (tmp_path / "report.md").exists()
