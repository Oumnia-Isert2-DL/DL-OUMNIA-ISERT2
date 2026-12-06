# V2.1 release audit

## Checkpoint identity

The released file contains the selected model state dictionary, provenance, epoch, best epoch and training history up to selection. The complete source checkpoint remains in the local experiment backup. Export copied all **149** tensor entries, including BatchNorm buffers. Their keys, shapes, dtypes and values were checked against the full checkpoint. Strict loading through `segmentation.evaluation.load_best` validated the architecture and split-manifest fingerprint. A CPU inference smoke check reconstructed a 131 × 195 RGB input at 131 × 195 using four padded or full tiles.

| Object | SHA-256 |
| --- | --- |
| V2.1 inference release, 74,313,813 bytes | `e78357a5e238fd7eed971c51e580105c2aba63f209e234d8a887e403e66895d6` |
| Epoch-23 complete checkpoint used for Test (local `best.pt` and `best_finetuned.pt` are identical) | `464f47d7f96c26c8e8d67d282ab024eb0d394e97ab26a62912df4255a03ff077` |
| Last recoverable resume checkpoint, epoch 34 | `f05dd82b8a32367ae8998146349b0e4d39e9c834731100c3368fc53210ce117c` |
| V1 release and local V1 best | `3f09cd3be07e7eaee3381b7985dc6ed23c3454a1a6dc58947aa731e2e71c8279` |
| Shared split manifest, LF-normalized | `ab4eda270391929cc592d75bda0f0bf05224ffdabf170557fcbbfbacda033383` |

The evaluated V2.1 file includes optimizer and resume state. The inference export omits these fields and therefore has its own file digest. Its machine-readable record binds both digests to epoch 23, Validation mIoU **0.7946803761585658**, the split and the archived Test report. [Release record](../models/releases/v2.1/release.json)

## Artifact inventory and evidence limits

| Available local evidence | Publication decision |
| --- | --- |
| `checkpoints/vgg16bn-baseline/` | Preserved V1 LFS release. Copied all 15 Test files, including per-scene and global metrics, matrices, charts and paired successful/difficult examples |
| `checkpoints/vgg16bn-finetune-v21/` | Verified four checkpoint roles. Kept original full checkpoints, lock and transfer ZIP local. Archived configuration, metadata, initial Validation, history, epoch metrics and Validation summary through epoch 34 |
| `checkpoints/notebook_recovery/` | Copied the executed Kaggle resume notebook, original embedded graph, recovery notes, final summary and five recovered rows. Kept the redundant ZIP local |
| `v21_test_results/`, including `v21_test_results.zip` | Verified the archive's 15 entries against the expanded files. Published one copy of each report artifact |
| `notebooks/5g-segmentation-v21-test-evaluation.ipynb` | Preserved the executed Kaggle evaluation with its outputs and original code |
| V2 training | Original configuration, trainer and notebook are present. Epoch-8 score and stop at epoch 10 are project-reported. A separate run directory, epoch-8 checkpoint and independent Test report were not found in the inspected project and surrounding files |
| V1 evaluation notebook | The Colab evaluation workflow and full V1 reports are available. A separately executed V1 notebook was not located |
| Late V2.1 training | Epoch 35 ran on Kaggle. Its exact numerical row, a complete machine-readable epoch 1–40 history, the final migration export and epoch-40 weights/resume state were not recovered |

The ignored local results directory also contains two earlier V1 preview images and private Casablanca outputs. The official V1 examples were taken from the complete checkpoint-side Test report.

The Kaggle training notebook restores the epoch-34 model, AdamW, scheduler, scaler, history and RNG state through the existing restore function after checking configuration and limiting environment differences to Python, torch and torchvision. Its saved output reports completion at epoch 40 and shows epochs 36–40 to six decimals. Its final export cell records an assertion failure because the experiment directory was unavailable. The recovery notes predate the final Test run and retain their original “pending” status as historical evidence. Use the later Test report for the final result. [Original epoch-34 summary](../experiments/v2.1/colab-through-34/validation_summary.json) · [Recovered final summary](../experiments/v2.1/kaggle-recovery/final_summary.txt) · [Recovered graph](../experiments/v2.1/kaggle-recovery/training_monitor.png)

The final Kaggle evaluation checked the original dataset fingerprint, loaded epoch 23 on CPU, then called `model.cuda().eval()` before scoring. Consequently the saved report has `device="cpu"` from loading and `gpu="Tesla T4"` and `cuda="13.0"` from evaluation. Both reports were checked by summing scene confusion matrices, recomputing global and scene IoUs and accuracy, and weighting scene CE by valid pixels. Test target counts matched manifest ownership. No new full Test pass was needed. [Executed evaluation notebook](../notebooks/5g-segmentation-v21-test-evaluation.ipynb)

## Interfaces for the next phase

| Need | Existing interface and contract |
| --- | --- |
| Load model | `segmentation.evaluation.load_best(Path("models/releases/v2.1/best.pt"), release="v2.1", device="cpu")` returns an evaluation-mode model and checkpoint metadata. Verify `info["checkpoint_sha256"]` against the release record |
| Preprocess a patch | `data_pipeline.dataset.normalize_rgb` accepts uint8 H×W×3 RGB and returns float32 normalized CHW. Supply normalized N×3×128×128 to `segmentation.evaluation.predict` for CPU integer IDs |
| Full-resolution IDs | `segmentation.image_viewer.stitch(rgb, lambda batch: predict(model, batch))` edge-pads incomplete tiles, crops predictions and returns an H×W uint8 CPU tensor |
| Class mask and overlay | `segmentation.external_viewer.external_panels(model, image_path)` returns original RGB, project-palette mask and 45% prediction overlay. `save_external` exports the mask, overlay and side-by-side image |
| Per-class predicted area | `torch.bincount(ids.long().flatten(), minlength=3)` returns pixel counts in class order. Divide by `ids.numel()` for image fractions. Physical areas need calibrated ground resolution |
| Performance | Read `experiments/{v1,v2.1}/test/metrics.json`. Read `per_scene` for individual scenes. `confusion_gt_rows_pred_cols` uses target rows and predicted columns. Each report's `checkpoint_sha256` identifies the full evaluated checkpoint |
| Existing interactive notebooks | The historical VS Code viewer reads local experiment paths and uses a CUDA-tagged report gate. The archived Kaggle report records CPU at load time and the slim release has a new file digest. Use the published JSON directly with the release record for V2.1 scores. External-image inference requires no Test report |

Example for a consumer that needs both labelled pixels and the matching Test metrics, run from the repository root:

```python
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from segmentation.evaluation import load_best, predict
from segmentation.image_viewer import stitch

directory = Path("models/releases/v2.1")
record = json.loads((directory / "release.json").read_bytes())
model, info = load_best(directory / "best.pt", release="v2.1")
assert info["checkpoint_sha256"] == record["sha256"]
raw_report = Path(record["test_metrics"]).read_bytes()
assert hashlib.sha256(raw_report).hexdigest() == record["test_metrics_sha256"]
report = json.loads(raw_report)
assert report["checkpoint_sha256"] == record["evaluated_checkpoint_sha256"]
with Image.open("inference_inputs/casablanca_aerial.jpeg") as source:
    ids = stitch(np.asarray(source.convert("RGB")), lambda batch: predict(model, batch))
counts = torch.bincount(ids.long().flatten(), minlength=3)
print(counts.tolist(), report["miou"])
```

## Release verification

- The offline suite passed 135 tests with the real CPU Validation-batch check enabled. Five hardware-gated CUDA tests were skipped on the CPU host.
- Ruff, Python compilation, dependency checks and notebook schema validation passed. All code cells in all seven notebooks compiled after IPython syntax transformation. Notebook validation did not execute historical training or Test cells.
- All 15 files in each published Test directory matched their local source copies. All ten V2.1 Test PNGs matched images embedded in the executed evaluation notebook. The recovered training graph and numerical rows for epochs 36–40 matched the executed resume notebook.
- Both Test metrics files, per-scene confusion matrices and valid-pixel counts were checked without running another evaluation. The comparison figures regenerate from these JSON files with `python -m scripts.plot_release_comparison`.
- Notebook source and saved text outputs were reviewed for credential patterns. Authentication cells read a named secret from the runtime. The repository contains the reference to that secret.

## Review and staging scope

The release groups are the README and audit, the LFS and ignore rules, the V2.1 model and release record, both final Test artifact directories, the separate Colab and Kaggle history directories, the comparison figures and plotting script, the workflow preview, release checks and the two executed Kaggle notebooks. Original Colab notebooks and operating code keep their historical interfaces. Two file-specific Ruff import exceptions preserve the executed Kaggle cells. The local dataset ZIP, private external inputs and outputs, complete training checkpoints and recovery archives stay outside the release index.

Review the prepared index with `git diff --cached --stat`, `git diff --cached --name-status` and `git show :models/releases/v2.1/best.pt`. The last command should display a short LFS pointer with the inference-release digest and size above.
