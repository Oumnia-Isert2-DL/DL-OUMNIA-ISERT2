# DL-OUMNIA-ISERT2
See [project setup and dataset instructions](PROJECT_SETUP.md).

## Model development and CPU training

For a Colab GPU experiment, upload [the training notebook](notebooks/train_colab.ipynb) and follow the [Drive setup, benchmark and resume guide](docs/colab_training.md).

The VGG16-BN U-Net implementation, one-batch benchmark, and commands for future training and resume are in the [model and training guide](docs/model_training.md). The initial encoder uses ImageNet classification weights. The segmentation decoder starts from random initialization.

## Continuous integration

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on pushes, pull
requests, and manual dispatch, using Ubuntu and Python 3.11. It installs Ruff, pytest, Pillow, NumPy and the explicitly CPU-only PyTorch/torchvision pair
from `requirements-ci.txt` to test data preparation and segmentation. It never downloads model weights.

The checks lint Python files for common errors and import ordering, compile
the reusable data package, scripts and test files, and run all tests discovered under `tests/`. The baseline tests
verify that both final XML files in `docs/diagrams/` exist, parse successfully
with Python's standard XML parser, and contain a draw.io document and diagram
page. These checks do not validate the model's scientific correctness or
rendered diagram layout.

LFS downloads are disabled in checkout and via `GIT_LFS_SKIP_SMUDGE=1`. CI keeps
LFS pointers and does not load the dataset, fetch pretrained weights, run full training or preprocess Potsdam. The model tests exercise a synthetic forward and backward pass. Data and diagram files are not changed by the
checks.

Run the same checks locally from the project root in PowerShell:

```powershell
# Use an existing .venv based on stable Python 3.11 (not 3.11.0rc1).
.\.venv\Scripts\python.exe -m pip install -r requirements-ci.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m compileall -q data_pipeline segmentation scripts tests
.\.venv\Scripts\python.exe -m pytest -q
```

Future data-preparation unit tests named `test_*.py` under `tests/` run
automatically. Use small synthetic inputs and temporary files so these tests
remain independent of Potsdam and pretrained weights. Add only the lightweight
libraries those tests actually need to `requirements-ci.txt`. Ruff also checks
syntax in future Python source files; extend the compile step to new source
directories when they exist. Synthetic tests import and exercise the audit
utility; CI does not scan the real dataset.

## Phase 1A: read-only dataset audit

Install the one audit dependency and inspect all local rasters from the project root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-audit.txt
.\.venv\Scripts\python.exe scripts/audit_dataset.py --dataset-root dataset/Potsdam_Dataset/potsdamRGB --context docs/dataset_audit_context.md
```

See [the measured audit report](docs/dataset_audit.md), the full counters and
integrity findings in [JSON](docs/dataset_audit.json), and the reviewed
[source evidence and open decisions](docs/dataset_audit_context.md). Regenerating
with `--context` includes the reviewed interpretation and records its hash.

The script processes one raster at a time, verifies PNG checksums and decoding,
counts stored mask values without assigning semantic names, compares pairs,
and analyses scene IDs and crop overlap. It streams file hashes, compares cached
download SHA256s when available, and records exact file/pixel denominators.
It does not use the network or modify input data. Outputs inside the configured
dataset root are rejected. Only the explicitly requested JSON/Markdown reports
are written; caches created by Python/testing remain outside the dataset.

`--max-files-per-group N` performs a deterministic sample per role/split;
reports explicitly show incomplete coverage. Filename inventory and spatial
coordinate analysis still cover all discovered files. Limits on image size and
unique mask values prevent unbounded decoding/histogram memory; skipped
histograms are reported rather than counted as complete. Existing file paths,
shapes, and hashes are retained as small metadata records, not pixel arrays.

The command returns 0 for a completed audit with no integrity/histogram issues,
1 when such issues were found, and 2 for an invalid invocation or I/O failure.
A sampled audit or a report with no integrity errors does not prove geographic
independence, correct semantic mapping, or suitability for training. No data
preparation, partition changes, or model work is implemented in Phase 1A.

## Data preparation: ready-to-use CPU loaders

The [preparation report](docs/data_preparation.md) records the final split,
class frequencies, overlap ownership, and geographic limitations. The
[verified label contract](configs/data/label_contract.json) resolves the
historical semantic uncertainty in the Phase 1A report through the publisher's
configured ISPRSDataset loading policy and versioned official source.

Exactly three targets are used: 0 Buildings (#2776D2), 1 Vegetation (#28A65A),
2 Roads/paved surfaces (#888F99). Raw IDs 3 and 4 both become vegetation.
Raw cars/clutter (5/6) become ignore_index=255. Impervious surfaces include
roads and other paving; this is not a roads-only ground-truth class.

Use stable Python 3.11. The second laptop uses Python
3.11.18 in its project-local `.venv`; system Python
was left in place. Do not recreate this environment with the old 3.11.0rc1
interpreter. On a fresh machine, first validate your stable Python, then create
an environment:

```powershell
python -c "import sys; assert sys.version_info[:2] == (3, 11) and sys.version_info.releaselevel == 'final', sys.version"
python -m venv .venv
```

From the repository root, install the CPU dependencies and generate/reproduce
the metadata manifest and documentation. Original files are only read:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-data.txt
.\.venv\Scripts\python.exe -m scripts.prepare_data
.\.venv\Scripts\python.exe -m scripts.smoke_data
```

The preparation command validates every pair against the completed audit's
content fingerprint, checks equality of overlapping RGB/GT pixels, compares
scene-block split candidates with excluded scene buffer bands, and writes
`configs/data/splits.json`. It does not duplicate/reorganize images or write
87,552 crops. Its scene split is deterministic and prioritizes isolation over
forcing 24/7/7. See the report for selected counts and excluded scenes.
Geographic independence and separation in metres are not claimed without
original georeferencing. Do not reshuffle the locked test partition to tune
model choices after development begins.

The training entry point consumes the same loaders exposed by this example:

```python
from data_pipeline import build_dataloaders, set_train_epoch, safe_cross_entropy

loaders = build_dataloaders(
    "dataset/Potsdam_Dataset/potsdamRGB",
    "configs/data/splits.json",
    batch_size=1,
    num_workers=0,
    seed=42,
)
set_train_epoch(loaders, 0)  # Repeat with the epoch number before each train iterator.
images, masks = next(iter(loaders["train"]))
# images: float32 [N, 3, 128, 128]; masks: int64 [N, 128, 128].
# Future three-channel logits: loss = safe_cross_entropy(logits, masks).
```

Train samples one random 128 crop per supervised 512 source per epoch by
default (`samples_per_image` is configurable), with paired horizontal/vertical
flips and quarter-turn rotations. All-ignored sources are excluded; random
all-ignored crops are retried and a deterministic fallback finds sparse valid
pixels. Val/Test use fixed grids without augmentation. Their GT ignores
non-owner overlap pixels, so each owned scene-coordinate pixel contributes at
most once to aggregate metrics. Count only `mask != 255` in metric denominators;
do not average per-patch accuracy without valid-pixel weighting.

All splits normalize RGB with the ImageNet mean/std after conversion to float32
[0,1]. No whole-image resizing, mask interpolation, or BGR conversion occurs.
Do not apply torchvision's classification resize/center-crop transform or
normalize an already normalized batch again. `normalize_rgb` is available from
`data_pipeline.dataset` for future consumers; no inference is implemented.

The loaders retain at most two decoded pairs per worker. They default to one
CPU sample per batch, zero workers, no pinning or persistent workers. For Windows
multiworker use, place the caller in `if __name__ == "__main__":`. Dataset crops
are independent of worker order and training shuffle is reseeded by
`set_train_epoch`. Val/Test are never shuffled. No full pixel dataset is preloaded.

The smoke command reads a few real batches and inspects at most 32 evenly
spaced crops per split to choose a diverse GT preview. This preview selection
does not change the fixed evaluation inputs or their metrics. It writes
[shape/dtype results](docs/data_smoke.json) plus three small
[RGB/GT/overlay examples](docs/data_examples/). Ignored GT pixels are transparent,
not a fourth semantic class. CI exercises data preparation, model gradients,
validation metrics and checkpoint recovery using synthetic inputs.

## Final Test on Colab and the local image viewer

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-visualization.txt
.\.venv\Scripts\python.exe -m scripts.pack_evaluation
code notebooks/test_visualization.ipynb
```

Upload `notebooks/test_colab.ipynb` to Colab. Choose a GPU runtime. Place the generated
`results/colab_evaluation.zip` in `MyDrive/5G DL/` or upload it at the prompt.
The bundle carries the exact evaluation source, tests, manifest and audit metadata.
Set the existing Potsdam ZIP path in the first cell and run the cells in order.
The notebook verifies the dataset and epoch-15 checkpoint hash, runs synthetic tests
and eight Validation batches, then streams all 8,836 Test crops once. Keep the
output directory after completion. An existing completed report opens directly;
an incomplete directory blocks a second pass and should be inspected before recovery.

Download the entire `MyDrive/5G DL/checkpoints/vgg16bn-baseline/test_results/`
directory and place it at `checkpoints/vgg16bn-baseline/test_results/` locally.
JSON includes global and scene-level confusion matrices, valid-pixel cross entropy
and overlap-corrected scores. CSV, Markdown, figures and example panels accompany it.
Two range examples per scene illustrate high and low crop mIoU. These examples
are chosen after inference and do not affect the reported scores.

In VS Code choose the project .venv kernel and run all viewer cells. Setup strictly
loads the local best.pt state into VGGUNet(weights=None) once. Choose a Validation
image or, after importing the matching official report, switch the partition to Test
and select an original image by filename. Each change evaluates sixteen normalized
128-pixel tiles on CPU and reconstructs one 512-pixel image. Transparent GT pixels
are excluded from image IoU. The notebook displays official dataset results separately.
