# Data preparation

Status: source loading contract verified; manifests and lazy CPU datasets implemented.

## Label contract

The publisher configures MMSegmentation ISPRSDataset and reduce_zero_label=True.
Versioned ISPRSDataset metadata names the reduced indices 0..5; the loader subtracts one from raw IDs 1..6.
This resolves the Phase 1A uncertainty using the published loading contract, not grayscale appearance.
See [verified evidence and source hashes](../configs/data/label_contract.json).

| Raw ID | Source class | Target ID | Target class |
| ---: | --- | ---: | --- |
| 1 | impervious_surface | 2 | Roads / paved surfaces |
| 2 | building | 0 | Buildings |
| 3 | low_vegetation | 1 | Vegetation |
| 4 | tree | 1 | Vegetation |
| 5 | car | 255 | Ignored |
| 6 | clutter | 255 | Ignored |

Source zero and already-ignored 255 are also ignored; other unexpected IDs fail.
Impervious surfaces are a proxy for roads **and other paved surfaces**, not a roads-only annotation.
Exactly three model channels remain: Buildings #2776D2, Vegetation #28A65A, Roads/paved #888F99.
There is one int64 class-ID mask per RGB crop; 255 is excluded from loss/metrics, not a fourth class.

## Chosen scene split

| Partition | Scenes | Original pairs | Full 128 grid | Owned 128 grid | Owned ignored % |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 22 | 3,168 | 50,688 | 48,598 | 7.078134 |
| val | 4 | 576 | 9,216 | 8,836 | 8.738885 |
| test | 4 | 576 | 9,216 | 8,836 | 3.091206 |
| excluded | 8 | 1,152 | 18,432 | 17,672 | 6.057908 |

Selection rule: `{'axis': 'row', 'cut': 3, 'train_high': True, 'secondary_cut': 11, 'swap_val_test': False}`. Valid candidates compared: 30.
Selection priorities: isolation and three-class presence, retained scene count, squared deviation from preferred scene counts, class-balance divergence, fixed tie order.
Owned grid counts for Train and excluded scenes are theoretical; only Val/Test use that grid.
The preferred 24/7/7 allocation is relaxed to retain explicit scene buffer bands.
Every source scene belongs to one partition, including its overlapping edge crops.
Excluded scenes stay on disk and in the manifest but are not loaded into Train/Val/Test.
No active partitions have edge- or corner-adjacent scene IDs. Cross-scene identical decoded imagery is also constrained.
The six old train/val boundaries are superseded by the new documented blocks and exclusions.
All crop-intersection RGB pixels and annotations were checked for equality before assigning pixel ownership.
**Geographic independence is not proven.** Grid relations are documented by ISPRS, but no local world coordinates
or verified metric separation distances are available. The buffer is a scene-grid exclusion, not a claimed metre distance.

- train: 5_10, 5_11, 5_12, 5_13, 5_14, 5_15, 6_10, 6_11, 6_12, 6_13, 6_14, 6_15, 6_7, 6_8, 6_9, 7_10, 7_11, 7_12, 7_13, 7_7, 7_8, 7_9.
- val: 2_10, 2_11, 3_10, 3_11.
- test: 2_13, 2_14, 3_13, 3_14.
- excluded: 2_12, 3_12, 4_10, 4_11, 4_12, 4_13, 4_14, 4_15.

## Class frequencies

Counts below are unique owned source pixels, before stochastic training crop selection.
Full original-patch frequencies, including overlap, are also retained in the JSON summary.
These are split-design statistics, not model performance. Freeze this manifest before future model work;
do not reuse the test partition for architecture, checkpoint or hyperparameter choices.

| Partition | Buildings | Vegetation | Roads/paved | Ignored |
| --- | ---: | ---: | ---: | ---: |
| train | 230,538,813 | 243,037,006 | 262,365,359 | 56,058,822 |
| val | 20,561,007 | 77,275,008 | 33,579,990 | 12,583,995 |
| test | 25,921,496 | 82,611,304 | 31,015,863 | 4,451,337 |
| excluded | 74,408,503 | 118,560,968 | 77,583,754 | 17,446,775 |

## Cropping, normalization and augmentation

Originals remain unchanged. No resized or duplicate dataset is written.
Train defaults to **3,133 random crops per epoch**, one per supervised original pair.
Use set_train_epoch(loaders, epoch) before every training iterator. Crops and flips/quarter-turn rotations
are derived from seed, epoch, virtual index and source path, independently of worker scheduling.
Training retries all-ignored random crops then searches the deterministic 128 grid. Entirely ignored sources are excluded.
Val/Test use the fixed 4x4 grid for each 512 source; wholly unowned grid tiles are omitted.
Non-owner overlap pixels become 255 in the GT only. This counts each scene-coordinate pixel once in metrics.
All-ignored evaluation crops remain valid inputs; safe_cross_entropy returns zero for their loss.
Metric denominators must count only target != 255; do not average patch accuracies or losses without weighting by valid pixels.
No arbitrary-angle rotation or interpolation is used. Each flip/90-degree rotation affects RGB and GT identically, Train only.
RGB uint8 -> float32 /255 -> channel normalization mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225).
Pillow reads RGB explicitly; no OpenCV/BGR conversion occurs. GT stays integer and is never normalized.
The same deterministic normalization applies to all splits and is exported as normalize_rgb for future consumers.

## Loading and reproducibility

Defaults: batch_size=1, num_workers=0, pin_memory=False, persistent_workers=False; at most two source pairs cached per worker.
Train shuffles; Val/Test do not. Increase workers/batch size only after measuring RAM. Windows multiworker entry points need a main guard.
Expected batches: images float32 [N,3,128,128], masks int64 [N,128,128], IDs {0,1,2,255}.
CPU torch/torchvision versions are pinned in requirements-data.txt. No model is instantiated and no weights are downloaded.
The manifest stores source paths, scene assignments, geometry, ownership, checksums, candidate scores and class counts.
Source content must match the completed full audit fingerprint before this manifest is written.

```python
from data_pipeline import build_dataloaders, set_train_epoch, safe_cross_entropy
loaders = build_dataloaders('dataset/Potsdam_Dataset/potsdamRGB', 'configs/data/splits.json')
set_train_epoch(loaders, 0)
images, masks = next(iter(loaders['train']))
```

This example only loads data. A future training script may use safe_cross_entropy(logits, masks);
no model, optimization, inference, antenna maps, or training loop is implemented here.
