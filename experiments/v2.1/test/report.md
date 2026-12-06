# Held-out Potsdam Test

Epoch 23 was selected on Validation before Test evaluation.
Four scenes, 576 pairs, 8,836 crops and 139,548,663 owned, labelled pixels.
IoUs use the global confusion matrix. GT 255 excludes cars, clutter and unowned overlap.

- Buildings: 79.42%
- Vegetation: 89.02%
- Roads / paved surfaces: 74.06%
- mIoU: 80.83%
- pixel_accuracy: 91.10%
- Valid-pixel cross entropy: 0.25638

Each scene contributes its lowest and highest crop mIoU among crops with at least 50% valid pixels.
These illustrate the range of performance. See metrics.json for coordinates and class-specific crop scores.
The spatial buffer separates scene IDs. Metric geographic independence has not been established.
