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
