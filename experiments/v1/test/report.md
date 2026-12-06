# Held-out Potsdam Test

Epoch 15 was selected on Validation before Test evaluation.
Four scenes, 576 pairs, 8,836 crops and 139,548,663 owned, labelled pixels.
IoUs use the global confusion matrix. GT 255 excludes cars, clutter and unowned overlap.

- Buildings: 73.80%
- Vegetation: 88.10%
- Roads / paved surfaces: 65.88%
- mIoU: 75.93%
- pixel_accuracy: 89.03%
- Valid-pixel cross entropy: 0.33541

Each scene contributes its lowest and highest crop mIoU among crops with at least 50% valid pixels.
These illustrate the range of performance. See metrics.json for coordinates and class-specific crop scores.
The spatial buffer separates scene IDs. Metric geographic independence has not been established.
