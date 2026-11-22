# Run the Potsdam experiment on a Colab GPU

## Open and configure the notebook

1. Open [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook**, and select `notebooks/train_colab.ipynb` from this checkout. The local notebook carries the CUDA integration and determinism fix for the pinned Git commit. To replace an older notebook, upload this file again, then choose **Runtime ? Disconnect and delete runtime** and connect to a fresh GPU session. Rerun sections 1?8 and review the configuration before using section 9. Re-enter the same Drive paths; credentials and Drive settings do not need changes. An existing runtime is deliberately rejected when its bundled source hashes differ.
2. Choose **Runtime → Change runtime type**, select a **GPU** hardware accelerator, save, and connect. Section 1 must report a GPU name, CUDA availability, free GPU memory and local disk capacity. GPU availability and session duration depend on your Colab allocation. [Colab FAQ](https://research.google.com/colaboratory/faq.html)
3. In section 2, set the following inputs and authorize the standard Drive mount. After mounting, the Files sidebar lets you copy the full paths. Rerun section 2 if you need to update them.

| Notebook input | What to enter |
|---|---|
| `ZIP_PATH` | Full mounted path to the **existing** Potsdam ZIP, for example `/content/drive/MyDrive/Potsdam_Dataset.zip` |
| `CHECKPOINT_PARENT` | Full mounted path to a writable persistent folder, for example `/content/drive/MyDrive/segmentation-runs` |
| `EXPERIMENT` | A unique name for a fresh run. Reuse the exact name to resume. |
| `PRIVATE_REPOSITORY` | Enable only if GitHub requires authentication. Create a read-only, repository-scoped Colab secret named `GITHUB_TOKEN` and allow this notebook to access it. |

4. Run section 3. It clones the repository into the temporary VM, skips LFS downloads and excludes the dataset directory from checkout. It checks out commit `7523e32477f1d42ec08cdd98cc218afc4bb955ef`, applies the notebook's bundled source patch, and verifies the resulting seven integration files (including the shared determinism utility and training config). This makes this notebook usable before the integration is pushed. The commit and patch digest identify the code used in the saved configuration. The private-repository option supplies the token to Git through a temporary askpass helper. Keep tokens out of cell text, URLs and outputs.
5. Run section 4. It displays the repository requirement files, keeps Colab’s installed CUDA torch/torchvision pair, and installs only missing support packages. It records the versions actually used. If the runtime has an incompatible torch/torchvision pair, reconnect to a standard Colab GPU runtime.

## Prepare and benchmark

6. Run section 5. The helper inventories the ZIP, checks free space for the ZIP plus extracted PNGs and 1 GiB of headroom, copies the archive locally, and stages verified PNGs. It accepts an enclosing dataset folder, ignores download-cache metadata, and rejects duplicate or unsafe entries. The published local path is `dataset/Potsdam_Dataset/potsdamRGB` under the checkout. A rerun verifies an existing local dataset. An interrupted or invalid extraction cannot publish its staging directory.
7. The source inventory must contain 3,456 train pairs and 2,016 val pairs. All 10,944 encoded PNGs must match the original manifest hashes and audit fingerprint. This read-only integrity check covers every source file. The model pipeline creates loaders solely for the manifest’s 22 Train and 4 Validation scenes. The 4 Test scenes and 8 buffer scenes supply no training or evaluation batches.
8. Run section 6. A fresh Colab VM needs the official torchvision VGG16-BN ImageNet checkpoint (about 528 MiB). The cell prints the source URL and cache status, checks the official hash on download, verifies all parameter counts and encoder freezing, and checks raw CUDA logits on a real Train crop.
9. Run section 7. Each batch size receives one warm-up and three measured batches per active split. The diagnostic model performs disposable updates. Production training starts from the verified pretrained encoder and a fresh decoder. The output includes memory in bytes, synchronized wall time in seconds, and projected hours for 5, 10 and 20 epochs. The projections include scheduled full Validation and the final epoch’s Validation. Drive export time, sustained thermals and Colab interruptions can change actual duration.
10. Review section 8. Set `EPOCHS` and optionally choose a successful measured batch size. The notebook starts at batch size 1, considers 2 and 4 with sufficient headroom, and favors the smallest batch within 10% of the fastest measured Train epoch. The chosen validation interval targets one validation second per three training seconds. The default optimizer settings, class mapping, frozen encoder, deterministic crops, full-validation mIoU and best-checkpoint selection come from the existing trainer.

**Academic decision before full training.** The encoder has ImageNet classification pretraining and the segmentation decoder is newly initialized. Obtain the supervisor’s decision on whether this satisfies the segmentation-pretraining requirement.

## Start, monitor and resume

11. Run section 9 to display **Start new GPU training**. Click it only when ready. The button serializes the selected configuration into a temporary local file and launches `python -u -m scripts.train --config ... --run ...` as a separate process. Both stdout and stderr (including PyTorch operation warnings) stream to the notebook. Running all setup cells displays the controls and performs the bounded benchmark. A fresh experiment requires a new directory. Use one active Colab session per experiment.
12. Checkpoints live under `CHECKPOINT_PARENT/EXPERIMENT/`. Each completed epoch produces `latest.pt` and updates `history.csv`. A new highest full-validation mIoU publishes `best.pt`. A skipped validation epoch has blank validation columns. Section 11 displays the last completed epoch, losses, per-class IoU, mIoU, best record, and the existing training-history plot. While the trainer occupies the kernel, you can inspect the CSV from Drive.
13. After a disconnect, reconnect to a GPU, run sections **1–5** with the same paths/name, then run **9** to define the button helper and **10** to display **Resume saved GPU training**. Click **Resume**. Resume uses the saved config and weights, so sections 6–8 can be skipped. The loader reconstructs the next epoch’s deterministic crops and shuffle. The trainer restores model, optimizer, CPU/CUDA, Python and NumPy random states. The config, code identifiers and software versions must match. If Colab changed its runtime image, use the original runtime version if available.
14. The trainer stages the latest checkpoint on VM disk, streams it to a temporary sibling in Drive, flushes it, compares SHA-256 with the source, and replaces the destination only on success. Best-checkpoint copies use the same verification. A partial epoch restarts from the preceding completed epoch. If the first epoch never finished, choose a new experiment name. A verified mounted-file readback establishes the local Drive mount’s view. After a disconnect, check the persistent files from the newly mounted session.


## Determinism policy and the CUDA loss fix

The previous `scripts.train.configure()` unconditionally called
`torch.use_deterministic_algorithms(True)`. Every `calibrate()` trial calls this
function, so a notebook cell that disabled strict determinism was overwritten.
On the reported Colab CUDA build, segmentation CrossEntropyLoss reaches
`nll_loss2d_forward_out_cuda_template`, which rejects strict deterministic mode.

`segmentation/reproducibility.py` now owns algorithm policy and global seeds.
`configs/training.json` explicitly selects `"determinism": "warn"`; section 5
exposes the same three choices through `DETERMINISM`. Configure it **before**
benchmarking. Section 7 passes `base` through the common trainer configuration
for every trial, and each result records the mode. Section 8 copies that mode
into the run configuration. Section 9's separate Python process reads this
configuration and calls the same helper before model construction. Changing a
notebook's global PyTorch flag cannot change the configured training policy.

| Mode | PyTorch algorithm behavior |
|---|---|
| `warn` (default) | `torch.use_deterministic_algorithms(True, warn_only=True)`: use deterministic implementations where available; report unsupported operations as warnings and continue. |
| `strict` | Enable deterministic algorithms with `warn_only=False`; unsupported operations raise errors. Use explicitly for debugging, including reproducing the original error where applicable. |
| `off` | Disable deterministic-algorithm enforcement; still set fixed seeds and preserve reproducible data selection. |

All modes retain Python, NumPy and torch seeds, existing crop/sampler seeding,
and CPU/CUDA checkpoint RNG restoration. cuDNN benchmarking is disabled;
cuDNN deterministic kernels are requested in `strict` and `warn`. The existing
`CUBLAS_WORKSPACE_CONFIG=:4096:8` setup remains before CUDA model work. No warning
filters are added. PyTorch may display a particular warning only once per
process. [PyTorch algorithm policy](https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html)

**Warning-only CUDA mode does not guarantee bit-for-bit reproducibility.**
Unsupported kernels can produce small numerical differences, including after
checkpoint resume. Fixed seeds and restored RNG state do not eliminate those
differences. Strict mode also does not promise identical results across software
versions, devices or platforms. [PyTorch reproducibility guidance](https://docs.pytorch.org/docs/stable/notes/randomness.html)

For compatibility, configs without the new key resolve to `warn` on CUDA and
`strict` on CPU. No config is mutated during initialization. Checkpoint config
and provenance matching remain strict, and restoration still happens after
initialization. New runs record the chosen mode. Do not change a saved run's
mode mid-resume. The updated notebook has a new integration patch digest:
older notebooks/checkpoints with another digest require their matching code;
this fix does not rewrite checkpoints or bypass that check.

The notebook retains pinned commit `7523e32477f1d42ec08cdd98cc218afc4bb955ef`
plus its bundled, SHA-256-verified integration patch. After editing bundled
sources, regenerate and verify it from the project root (the pinned commit must
exist in local Git history):

```powershell
.\.venv\Scripts\python.exe -m scripts.update_colab_notebook
.\.venv\Scripts\python.exe -m scripts.update_colab_notebook --check
```

The tests check the bundle against current source, reconstruct/apply its patch,
and verify policy transfer into the training subprocess. Locally, run Ruff,
compilation and the synthetic suite:

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m compileall -q data_pipeline segmentation scripts tests
.\.venv\Scripts\python.exe -m pytest -q -rs
```

CUDA regression tests are skipped when CUDA is unavailable. On a GPU checkout
with pytest installed, the following runs the actual mixed-label CUDA loss,
VGG16-BN/U-Net forward/backward optimizer step with random diagnostic weights,
and CUDA checkpoint/RNG restoration. It uses synthetic tensors and downloads
no dataset or weights:

```bash
python -m pytest -q -rs tests/test_determinism.py tests/test_colab.py -k cuda
```

These bounded tests do not launch full training or evaluate Test.

## Export and inference

Run section 12 and download the selected `best.pt` using the Drive website. On the laptop run `Get-FileHash .\best.pt -Algorithm SHA256` and compare the result with the printed digest. Keep the run config and CSV alongside the exported checkpoint.

For later inference on trusted project checkpoints, reconstruct the model and load its state. Supply RGB crops with the existing Data Preparation normalization. Class IDs follow the order Buildings, Vegetation, Roads/paved.

```python
import torch
from segmentation.model import VGGUNet

state = torch.load("best.pt", map_location="cpu", weights_only=True)
model = VGGUNet(weights=None)
model.load_state_dict(state["model"])
model.eval()
with torch.inference_mode():
    class_ids = model(normalized_rgb_batch).argmax(dim=1)
```

For optional GitHub publication, first confirm the repository’s LFS quota and permissions. Copy only the chosen verified file to `artifacts/best.pt`. From the repository root, run `git lfs track "artifacts/*.pt"`, stage `.gitattributes`, then use `git add -f -- artifacts/best.pt` because the project ignores model files by default. Inspect `git lfs ls-files` and `git diff --cached --stat` before making your own commit and push. The notebook performs no GitHub upload.
