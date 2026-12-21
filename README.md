# 5G Planning Studio V3.0.3 — Final Release

**Aerial image segmentation for 5G network planning**

This project classifies aerial RGB imagery into buildings, vegetation and paved surfaces. A radio planner can use these layers to describe the environment around candidate sites. RF coverage, RSRP, SINR, radio line of sight and optimal antenna placement require additional inputs and propagation modelling.

**Segmentation Model V2.1** powers Studio. Its epoch-23 checkpoint achieved **79.4680% Validation mIoU** and **80.8332% Test mIoU**. The largest Test gain over V1 was on roads and paving, **+8.1782 percentage points**. [Release fingerprints and evidence](docs/release_audit.md)

![Project workflow from development through training, evaluation and model release](docs/diagrams/workflow-preview.svg)

[Editable segmentation workflow](docs/diagrams/Segmentation_Workflow.drawio.xml) · [Architecture diagram](docs/diagrams/VGGNET%20Architecture.xml)

[V3.0.2 engine evaluation](app/GEOSPATIAL.md) · [Studio verification](app/VERIFICATION.md)

## Start Studio with Docker

From a checkout with Git LFS and Docker Compose v2, run these commands at the repository root. For an application-only checkout, first set `git config --local lfs.fetchinclude models/releases/v2.1/best.pt`. Otherwise an unrestricted pull can also fetch the historical dataset and model.

```sh
git lfs pull
docker compose up --build
```

Open [Studio on localhost](http://localhost:8769) and choose **Apply Segmentation → Use demo image → Run segmentation**. A single CPU process serves the compiled UI and model. Uploaded images and predictions stay in memory. [Deployment, model verification and reference elevations](app/README.md#docker-deployment) · [Native Windows setup](app/README.md#first-installation-on-windows)

![Studio home with eight services](app/screenshots/home.png)

## What the application does

| Workspace | Function |
| --- | --- |
| [Segmentation](app/screenshots/segmentation.png) | Upload RGB imagery, compare the original with the three-class prediction, inspect class totals and export native masks, overlays and statistics. |
| [Obstacle Density](app/screenshots/density.png) | Inspect weighted grid cells, partial edges, distribution charts and downloadable spatial summaries. |
| [Line of Sight](app/screenshots/reference-ray.png) | Select an observer, inspect individual rays and identify the first blocking surface using verified or assumed heights. |
| [Antenna Placement](app/screenshots/placement.png) | Search eligible roof interiors and display one best evaluated site, a full-image visibility map and PNG, CSV, JSON and ZIP exports. |
| [Building Height Estimation](app/screenshots/synthetic-heights.png) | Automatically associate shadows with roofs, inspect profiles and export relative indices. The linked example is a controlled synthetic scene. |
| [Dataset](app/screenshots/dataset.png) | Review partitions, label mapping, examples and preparation. |
| [Analytics](app/screenshots/analytics.png) | Inspect release metrics, loss, Validation mIoU, learning rates and Test confusion matrices in one dashboard. |
| [Architecture](app/screenshots/architecture.png) | Explore the archived network, workflow and toolchain diagrams and download the original Draw.io sources. |

![Single rooftop recommendation with verified Potsdam reference elevations](app/screenshots/placement.png)

### Planning assumptions

- **Density** uses D = (building pixels + 0.4 × vegetation pixels + 0 × paved pixels) / total pixels. The density explorer allows sensitivity analysis. Placement fixes these weights and computes D once per analysis on a separate mask. Vehicle suppression is heuristic because the model has no vehicle class.
- **Binary visibility** uses one shared ray tracer. Green includes paths clear after ignoring the initial host roof. Red requires a subsequent obstacle. Unassessed pixels are transparent. Paving, roads, crosswalks and flagged vehicles cannot themselves obstruct rays. **Automatic** uses verified DSM/nDSM surfaces for the matching Potsdam image. Other uploads use **Assumed heights** on flat ground with 10 m buildings and no vegetation height. Both pages share [Advanced Settings](app/README.md#height-aware-geometry) for building height where applicable, mount (10 m above roof or ground), receiver (1.5 m above ground) and an optional **2D** footprint comparison. No extra data download is needed.
- **Rooftop suitability** uses **S = 100 × [0.75L + 0.25(1 − D)]**. L is the fraction of assessed outdoor rays that clear the path. The full image diagonal covers the search. Every site uses the same sampled targets. Global D is constant across sites, so L determines their ranking. No eligible roof means no recommendation.
- **Relative height** uses adaptive luminance and HSV filtering, connected shadows, roof contacts and directional profile agreement. The longest accepted shadow has index 100 within its image. Pixel lengths assume common illumination and approximately level terrain. They cannot supply metric elevations. [The real demo](app/screenshots/heights.png) has no reliable shadow associations, but can use the independent [reference data](app/README.md#automatic-placement-and-verified-elevation) for placement.

Geometric visibility and suitability do not establish deployment feasibility, diffraction, RF coverage, RSRP or SINR. Class errors and reference-surface artifacts can alter individual rays. Alternative architecture comparison was not implemented. [Methods and limits](app/README.md) · [Verification and screenshots](app/VERIFICATION.md)

## Data and model

The Potsdam mirror contains **5,472 paired 512 × 512 RGB images and masks**. The split groups tiles by source scene. Eight buffer scenes separate the selected scene groups. The available coordinates establish tile ownership within a scene. Physical separation in metres has not been verified.

| Partition | Scenes | Pairs |
| --- | ---: | ---: |
| Train | 22 | 3,168 |
| Validation | 4 | 576 |
| Test | 4 | 576 |
| Excluded buffer | 8 | 1,152 |

Train samples paired 128 × 128 crops. Validation and Test use fixed crops with an ownership mask so overlapping source pixels contribute once. RGB is converted to float in [0, 1] and normalized with ImageNet channel means and standard deviations. The ground-truth ignore value is 255, covering cars, clutter and unowned overlap in evaluation. [Split manifest](configs/data/splits.json) · [Preparation and integrity checks](docs/data_preparation.md) · [Label contract](configs/data/label_contract.json)

| Target ID | Meaning | Display color |
| ---: | --- | --- |
| 0 | Buildings | Blue `#2776D2` |
| 1 | Vegetation, including trees and low vegetation | Green `#28A65A` |
| 2 | Roads and other paved or impervious surfaces | Gray `#888F99` |

The U-Net uses an ImageNet-pretrained VGG16-BN encoder and four skip-connected decoder blocks. A 128 × 128 RGB patch produces three logits per pixel. Of **18,555,395 parameters**, 14,723,136 belong to the encoder and 3,832,259 to the decoder and head. [Model implementation](segmentation/model.py)

## Training runs and checkpoint selection

| Experiment | Training | Best Validation candidate | Selection |
| --- | --- | --- | --- |
| V1 | Frozen encoder, trainable decoder/head, 20 epochs | 78.7675%, epoch 15 | Released baseline |
| V2 | Full network initialized from V1, stopped after epoch 10 | 77.8679%, epoch 8 (project record) | Below V1. The trainer retains V1 as fallback. No independent V2 Test run |
| V2.1 | Full network initialized from the original V1, 40 epochs | **79.4680%, epoch 23** | Released. Epoch 40 achieved 78.5456% |

V2.1 used AdamW, weight decay 0.001, batch size 32, mixed precision and gradient clipping at norm 1. Peak learning rates ranged from 1e-6 to 1e-5 across the five encoder stages and reached 3e-5 for the decoder/head. Three warmup epochs preceded cosine decay. Encoder BatchNorm statistics stayed fixed while affine parameters learned. Train-only photometric augmentation supplemented paired geometry. Training used equal parts cross-entropy and soft Dice. Validation mIoU selected checkpoints, with no metric-based early stopping. Compare historical CE using the separate CE diagnostic. [Training recipe](configs/finetune_v21.json) · [Colab controls and resume](docs/optimized_finetuning.md)

Colab ran epochs 1–34 with PyTorch 2.14.1+cu130. Kaggle restored the checkpoint and completed epochs 35–40 with 2.11.0+cu130. The original numeric history ends at 34. A saved summary and graph establish completion, and five rounded rows survive for epochs 36–40. Exact epoch-35 metrics and the epoch-40 checkpoint are unavailable. The archived resume notebook checks configuration and permits only Python, PyTorch and torchvision provenance differences. Seeded sampling and restored training state support replay, but CUDA kernels and different software versions prevent a bitwise guarantee. [Original history](experiments/v2.1/colab-through-34/history.csv) · [Recovered rows](experiments/v2.1/kaggle-recovery/recovered_epochs_36_40.csv) · [Executed resume notebook](notebooks/5g-segmentation-v21-resume.ipynb)

## Final Test results

Both reports cover the same **4 scenes, 576 image pairs, 8,836 deterministic crops and 139,548,663 owned labelled pixels**. IoUs derive from the summed confusion matrix. Test was excluded from weight optimization and checkpoint selection throughout. V1 had already been evaluated on these scenes before V2.1 was evaluated.

| Metric | V1 | V2.1 | Change |
| --- | ---: | ---: | ---: |
| Mean IoU | 75.9281% | 80.8332% | +4.9052 pp |
| Pixel accuracy | 89.0284% | 91.0985% | +2.0701 pp |
| Buildings IoU | 73.8044% | 79.4250% | +5.6206 pp |
| Vegetation IoU | 88.0983% | 89.0150% | +0.9167 pp |
| Roads / paved IoU | 65.8814% | 74.0596% | +8.1782 pp |
| Valid-pixel cross-entropy | 0.335412 | 0.256378 | −0.079034 |

![Global scores on the held-out Potsdam scenes](experiments/comparison/global.svg)

Gains varied by scene. Mean IoU increased on three scenes and decreased slightly on scene 2_14. The archived reports include per-scene confusion matrices, class distributions, error analysis and eight example panels per model. [Per-scene comparison](experiments/comparison/scenes.svg) · [V1 Test report and artifacts](experiments/v1/test/) · [V2.1 Test report and artifacts](experiments/v2.1/test/) · [Executed final evaluation](notebooks/5g-segmentation-v21-test-evaluation.ipynb)

## Install and run CPU inference

Use Python 3.11 and Git LFS. For an inference-only checkout, skip automatic LFS downloads and retrieve just the released model. These PowerShell commands start in the directory where you want the project.

```powershell
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone https://github.com/Oumnia-Isert2-DL/DL-OUMNIA-ISERT2.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
Set-Location DL-OUMNIA-ISERT2
git lfs pull --include="models/releases/v2.1/best.pt" --exclude=""
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-visualization.txt
```

Run the following from the project root with the project interpreter. Supply a local PNG or JPEG at the example path. The viewer converts it to RGB, predicts one 128-pixel tile at a time, pads edge tiles and crops the reconstructed output to the original dimensions.

```python
from pathlib import Path
from segmentation.evaluation import load_best
from segmentation.external_viewer import external_panels, save_external

model, info = load_best(Path("models/releases/v2.1/best.pt"), release="v2.1", device="cpu")
image = Path("inference_inputs/casablanca_aerial.jpeg")
layers = external_panels(model, image)
paths = save_external(image, layers)
print(info["epoch"], paths)
```

External predictions are qualitative. Ground sampling distance, regional building styles, viewing geometry, compression and independent tile boundaries can affect the mask. Without local annotations, Casablanca accuracy is unknown. [Reusable inference and reporting interfaces](docs/release_audit.md#interfaces-for-the-next-phase)

## Repository map

| Path | Contents |
| --- | --- |
| `app/` | React dashboard, FastAPI service, elevation importer, tests and screenshots |
| `Dockerfile`, `compose.yaml`, `.dockerignore` | CPU deployment and restricted build context |
| `segmentation/`, `data_pipeline/` | Model, evaluation, native-size inference, normalization, labels, crops and ownership |
| `configs/` | Training recipes, label contract and locked scene manifest |
| `scripts/` | Preparation, benchmarking, training, evaluation and release plotting |
| `models/releases/{v1,v2.1}/` | LFS checkpoints for inference |
| `experiments/` | Archived Test outputs, partial and recovered histories, comparison figures |
| `notebooks/` | Original Colab workflows, VS Code viewer, executed Kaggle resume and Test records |
| `docs/` | Dataset methodology, diagrams, historical training guides and release audit |
| `tests/`, `.github/workflows/` | Automated checks and CI |
| `dataset/` | Original dataset layout with paired PNGs managed by LFS |

For dataset-backed work, follow the [dataset setup](PROJECT_SETUP.md). The [baseline](docs/colab_training.md), [first fine-tuning run](docs/RETRAINING_PIPELINE.md) and [optimized run](docs/optimized_finetuning.md) retain their historical instructions. The archived Kaggle notebooks reference private mounted inputs and a named secret. Read their saved outputs to inspect the experiments.

```powershell
.\.venv\Scripts\python -m pip install -r requirements-ci.txt
.\.venv\Scripts\python -m ruff check .
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m scripts.plot_release_comparison
```

Plot generation uses Matplotlib from `requirements-visualization.txt` and reads only the published metrics. The next application phase can consume the released model and documented interfaces independently of training.
