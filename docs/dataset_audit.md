# Dataset audit - Phase 1A

Dataset root: `C:/Users/Nadelta/Documents/5G DL/dataset/Potsdam_Dataset/potsdamRGB`.

Read-only inspection; no pixel conversion, remapping, partition changes, or network access.

Software: Python 3.11.0rc1; Pillow 13.0.0.

## Coverage and integrity

- Raster files discovered: **10,944**.
- Attempted: **10,944**; fully decoded: **10,944**.
- Decoded raster pixels (images plus masks): **2,868,903,936**.
- Mask pixels included in exact histograms: **1,434,451,968**.
- All files attempted: **True**. Histograms cover only successfully counted masks.
- Unmaterialized LFS pointer files: **0**; unreadable/corrupt files: **0**.
- Integrity/histogram issues: **0** (all details in the JSON report).

Counts include repeated source pixels where existing patches overlap; they are not spatially deduplicated.

| Directory | Found | Decoded | Pixels | Width x height | Mode | Format / channels / PNG bit depth |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `ann_dir/train` | 3,456 | 3,456 | 905,969,664 | {'512x512': 3456} | {'L': 3456} | {'PNG': 3456} / {'1': 3456} / {'8': 3456} |
| `ann_dir/val` | 2,016 | 2,016 | 528,482,304 | {'512x512': 2016} | {'L': 2016} | {'PNG': 2016} / {'1': 2016} / {'8': 2016} |
| `img_dir/train` | 3,456 | 3,456 | 905,969,664 | {'512x512': 3456} | {'RGB': 3456} | {'PNG': 3456} / {'3': 3456} / {'8': 3456} |
| `img_dir/val` | 2,016 | 2,016 | 528,482,304 | {'512x512': 2016} | {'RGB': 2016} | {'PNG': 2016} / {'3': 2016} / {'8': 2016} |

## Pairing

Relative stems within each split are matched, allowing different image/mask extensions.
Ambiguous stems are reported rather than silently choosing a file.

| Split | Filename pairs | Dimensions compared | Mismatches | Missing masks | Missing images | Ambiguous stems |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 3,456 | 3,456 | 0 | 0 | 0 | 0 |
| val | 2,016 | 2,016 | 0 | 0 | 0 | 0 |

## Annotation encoding and observed values

`L` means stored 8-bit grayscale values, not RGB colors. `P` means stored palette indices;
display colors and transparency are recorded separately in JSON. RGB/RGBA masks are counted
as complete color tuples. No semantic class name is inferred from a number or color.

| Split / mode | Stored value | Pixel count | % of counted mask pixels in split |
| --- | --- | ---: | ---: |
| train / L | `1` | 258,205,058 | 28.500409 |
| train / L | `2` | 242,292,883 | 26.744039 |
| train / L | `3` | 211,816,797 | 23.380120 |
| train / L | `4` | 132,541,060 | 14.629746 |
| train / L | `5` | 15,367,012 | 1.696195 |
| train / L | `6` | 45,746,854 | 5.049491 |
| val / L | `1` | 165,614,488 | 31.337755 |
| val / L | `2` | 126,314,655 | 23.901397 |
| val / L | `3` | 111,114,540 | 21.025215 |
| val / L | `4` | 90,644,349 | 17.151823 |
| val / L | `5` | 10,351,625 | 1.958746 |
| val / L | `6` | 24,442,647 | 4.625064 |

Combined observed distribution (all counted masks; repeated crop pixels included):

| Mode / stored value | Pixel count | % of all counted mask pixels |
| --- | ---: | ---: |
| L / `1` | 423,819,546 | 29.545747 |
| L / `2` | 368,607,538 | 25.696750 |
| L / `3` | 322,931,337 | 22.512524 |
| L / `4` | 223,185,409 | 15.558932 |
| L / `5` | 25,718,637 | 1.792924 |
| L / `6` | 70,189,501 | 4.893123 |

Representative files (the JSON also records their hashes and per-file values):

- `ann_dir/train/2_10_0_0_512_512.png`: 512x512, L; stored-value counts {'1': 110121, '2': 67023, '3': 40942, '4': 33466, '5': 10592}.
- `ann_dir/val/2_13_0_0_512_512.png`: 512x512, L; stored-value counts {'1': 41378, '3': 134827, '4': 85460, '6': 479}.
- `img_dir/train/2_10_0_0_512_512.png`: 512x512, RGB; stored-value counts not counted for RGB input images.
- `img_dir/val/2_13_0_0_512_512.png`: 512x512, RGB; stored-value counts not counted for RGB input images.

## Existing partitions and spatial risk

Existing splits: train, val. A missing test split is not created.
Filename convention: scene_row_scene_col_x0_y0_x1_y1 (hypothesis checked against raster dimensions).
Recognized crop filenames: 5,472; unrecognized: 0.
Source-scene counts by existing split: {'train': 24, 'val': 14}.
Source-scene IDs: 38; shared across splits: 0.
Cross-split coordinate-overlap pairs within the same scene: 0.
Cross-split identical decoded-image groups: 0 (inspected images only).
Within-split positive-area crop-overlap pairs: 988.
Unique scene-coordinate pixels: 1,368,000,000; repeated patch-coordinate pixels: 66,451,968.
Coordinate statistics use ALL inventoried filenames, not a pixel sample; they depend on the filename interpretation.

| Scene ID | Files by split | Coordinate extent | Unique pixels | Repeated patch pixels |
| --- | --- | --- | ---: | ---: |
| 2_10 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 2_11 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 2_12 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 2_13 | {'val': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 2_14 | {'val': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 3_10 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 3_11 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 3_12 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 3_13 | {'val': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 3_14 | {'val': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 4_10 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 4_11 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 4_12 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 4_13 | {'val': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 4_14 | {'val': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 4_15 | {'val': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 5_10 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 5_11 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 5_12 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 5_13 | {'val': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 5_14 | {'val': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 5_15 | {'val': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 6_10 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 6_11 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 6_12 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 6_13 | {'val': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 6_14 | {'val': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 6_15 | {'val': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 6_7 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 6_8 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 6_9 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 7_10 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 7_11 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 7_12 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 7_13 | {'val': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 7_7 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 7_8 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |
| 7_9 | {'train': 144} | [0, 0, 6000, 6000] | 36,000,000 | 1,748,736 |

Cross-split Manhattan-adjacent scene-ID pairs: [['2_12', '2_13'], ['3_12', '3_13'], ['4_12', '4_13'], ['5_12', '5_13'], ['6_12', '6_13'], ['7_12', '7_13']].

No shared scene IDs or pixel duplicates does not prove geographic independence. Adjacency is a
filename-based hypothesis until checked against authoritative tile layout/georeferencing.

## Download provenance and reproducibility

Cached download revisions: `{'a04586162b90dffd44dafa01fc558f4427682302': 10944}`.
Encoded-file SHA256 vs cached download checksums: 10,944 matches / 10,944 comparisons.
Inspected-content fingerprint: `0d852d691638f66c070e66b6e8779b8ec5b1bb0c51f94db1e995d403d79637ad`.

The fingerprint covers ordered relative paths plus SHA256 hashes of attempted files; it is not a hash of uninspected files.
CRC verification, full decoding, streamed file hashes, and file-size/mtime checks are performed per attempted file.

## Decisions still required

Confirm the derivative dataset's numeric label semantics and ignore/background policy from its publisher.
Define treatment of classes outside buildings, vegetation, and open/paved surfaces before any three-class mapping.
Keep all overlapping crops from each source scene together; assess neighbouring-scene buffers before choosing a held-out protocol.
The existing patch size and future 128x128 inputs require a later, separately reviewed preparation decision.
No partition ratios, label map, preprocessing, or model changes are implemented by this audit.

## Reviewed source evidence and semantic uncertainty

Source review date: 2026-11-21. This section is a reviewed interpretation, not
a label conversion. Its SHA256 is recorded in the generated JSON report.

- The [Hugging Face dataset card at the downloaded revision](https://huggingface.co/datasets/wsdwJohn1231/Geo_dataset/blob/a04586162b90dffd44dafa01fc558f4427682302/README.md)
  links the Earth-Adapter paper, but leaves the dataset structure and annotation
  process undocumented. The small card and API directory listing were fetched;
  no raster files were downloaded.
- The [publisher's Earth-Adapter repository](https://github.com/VisionXLab/Earth-Adapter/tree/49a8ff8d68f516bae2e579082c574dde31207129)
  links that Hugging Face dataset and describes preprocessed 512x512 patches.
  Its [Potsdam configuration](https://github.com/VisionXLab/Earth-Adapter/blob/49a8ff8d68f516bae2e579082c574dde31207129/configs/_base_/SS_dataset/potsdam.py)
  uses `LoadAnnotations(reduce_zero_label=True)`, the same train/val directory
  layout, and aliases its test dataloader to validation. Its model configuration
  specifies six classes. These confirm the publisher's intended loading policy,
  not a complete numeric class dictionary for the downloaded annotation files.
- The [OpenMMLab Potsdam converter](https://github.com/open-mmlab/mmsegmentation/blob/main/tools/dataset_converters/potsdam.py)
  uses the same filename convention and exactly the observed train/val scene-ID
  lists. The [OpenMMLab Potsdam dataset definition](https://github.com/open-mmlab/mmsegmentation/blob/main/mmseg/datasets/potsdam.py)
  supplies six class names. This is strong corroborating evidence, but the
  publisher has not explicitly identified the converter revision used for this
  mirror. OpenMMLab reads colors in BGR; confusing its conversion constants with
  RGB would swap several label meanings.

| Stored ID | Source-consistent semantic hypothesis | Confirmation status for this mirror |
| --- | --- | --- |
| 1 | Impervious surfaces | Needs publisher/conversion provenance confirmation |
| 2 | Buildings | Needs publisher/conversion provenance confirmation |
| 3 | Low vegetation | Needs publisher/conversion provenance confirmation |
| 4 | Trees | Needs publisher/conversion provenance confirmation |
| 5 | Cars | Needs publisher/conversion provenance confirmation |
| 6 | Clutter/background | Needs publisher/conversion provenance confirmation |

These hypotheses follow the cited conversion logic, not the appearance of
grayscale numbers. No IDs have been renamed or remapped. In the cited loading
policy, zero would be ignored; its actual occurrence is determined by the
measured histogram, not presumed. Do not automatically treat ID 6 as ignored:
the publisher's six-output configuration and the older five-class conventions
found in other projects are different evaluation choices.

## Spatial interpretation and evaluation limitations

The [official ISPRS Potsdam description](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx)
identifies source tiles by row and column and describes adjacent tiles as
contiguous. This supports interpreting the first two filename fields as source
scene IDs and the last four as crop coordinates. The observed maxima are
consistent with the benchmark's 6000x6000 source tiles.

Scene-disjoint partitions are therefore feasible using the existing scene IDs,
but scene-disjoint does not mean geographically independent. Neighbouring scenes
across the current partition boundary can remain spatially related. The report
enumerates those boundaries. A future 128x128 patch split must keep descendants
of each source scene together, including the already overlapping edge crops.
No split ratios or assignments are selected here.

The local derivative contains train and val folders only. The publisher's test
alias is not an independent test partition. Original benchmark evaluation status
cannot be inferred just from this mirror's directory names. No world-file or projection sidecars were found in the inventoried PNG
tree; the representative PNGs have no recorded metadata fields. Embedded
georeferencing was not independently validated. Exact coordinates, separation
distances, and any buffer in metres require original georeferencing. Filename
overlap checks and decoded-image hashes cannot rule out every near-duplicate or
unrecorded cross-scene relationship.

## Decisions before Phase 1B

1. Obtain or verify the mirror's numeric annotation contract and the treatment
   of zero, cars, and clutter/background. Reconcile it with a few original
   source annotations or publisher-confirmed metadata before approving labels.
2. Define the three target classes precisely. Merging low vegetation and trees
   is plausible only after their IDs are confirmed. Decide whether cars and
   clutter should be ignored or handled separately; neither is automatically
   an open/paved surface. Define loss and metric behaviour for ignored pixels.
3. Establish a held-out protocol using source-scene groups and, if needed,
   geographic blocks/buffers. Keep overlapping crops together and reserve a
   separate evaluation set before any later 128x128 preparation. Do not yet
   choose final ratios.
4. Review overlap-weighted class frequencies and the later 512-to-128 preparation
   policy. The audit does not resize, augment, normalize, convert labels, create
   partitions, or implement a model.
