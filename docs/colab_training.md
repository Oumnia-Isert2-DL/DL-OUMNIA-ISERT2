# Run the Potsdam experiment on a Colab GPU

## Open and configure the notebook

1. Open [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook**, and select `notebooks/train_colab.ipynb` from this checkout. The local notebook carries the CUDA integration patch for the pinned Git commit.
2. Choose **Runtime → Change runtime type**, select a **GPU** hardware accelerator, save, and connect. Section 1 must report a GPU name, CUDA availability, free GPU memory and local disk capacity. GPU availability and session duration depend on your Colab allocation. [Colab FAQ](https://research.google.com/colaboratory/faq.html)
3. In section 2, set the following inputs and authorize the standard Drive mount. After mounting, the Files sidebar lets you copy the full paths. Rerun section 2 if you need to update them.

| Notebook input | What to enter |
|---|---|
| `ZIP_PATH` | Full mounted path to the **existing** Potsdam ZIP, for example `/content/drive/MyDrive/Potsdam_Dataset.zip` |
| `CHECKPOINT_PARENT` | Full mounted path to a writable persistent folder, for example `/content/drive/MyDrive/segmentation-runs` |
| `EXPERIMENT` | A unique name for a fresh run. Reuse the exact name to resume. |
| `PRIVATE_REPOSITORY` | Enable only if GitHub requires authentication. Create a read-only, repository-scoped Colab secret named `GITHUB_TOKEN` and allow this notebook to access it. |

4. Run section 3. It clones the repository into the temporary VM, skips LFS downloads and excludes the dataset directory from checkout. It checks out commit `7523e32477f1d42ec08cdd98cc218afc4bb955ef`, applies the notebook's bundled source patch, and verifies the resulting five integration files. This makes this notebook usable before the integration is pushed. The commit and patch digest identify the code used in the saved configuration. The private-repository option supplies the token to Git through a temporary askpass helper. Keep tokens out of cell text, URLs and outputs.
5. Run section 4. It displays the repository requirement files, keeps Colab’s installed CUDA torch/torchvision pair, and installs only missing support packages. It records the versions actually used. If the runtime has an incompatible torch/torchvision pair, reconnect to a standard Colab GPU runtime.

## Prepare and benchmark

6. Run section 5. The helper inventories the ZIP, checks free space for the ZIP plus extracted PNGs and 1 GiB of headroom, copies the archive locally, and stages verified PNGs. It accepts an enclosing dataset folder, ignores download-cache metadata, and rejects duplicate or unsafe entries. The published local path is `dataset/Potsdam_Dataset/potsdamRGB` under the checkout. A rerun verifies an existing local dataset. An interrupted or invalid extraction cannot publish its staging directory.
7. The source inventory must contain 3,456 train pairs and 2,016 val pairs. All 10,944 encoded PNGs must match the original manifest hashes and audit fingerprint. This read-only integrity check covers every source file. The model pipeline creates loaders solely for the manifest’s 22 Train and 4 Validation scenes. The 4 Test scenes and 8 buffer scenes supply no training or evaluation batches.
8. Run section 6. A fresh Colab VM needs the official torchvision VGG16-BN ImageNet checkpoint (about 528 MiB). The cell prints the source URL and cache status, checks the official hash on download, verifies all parameter counts and encoder freezing, and checks raw CUDA logits on a real Train crop.
9. Run section 7. Each batch size receives one warm-up and three measured batches per active split. The diagnostic model performs disposable updates. Production training starts from the verified pretrained encoder and a fresh decoder. The output includes memory in bytes, synchronized wall time in seconds, and projected hours for 5, 10 and 20 epochs. The projections include scheduled full Validation and the final epoch’s Validation. Drive export time, sustained thermals and Colab interruptions can change actual duration.
10. Review section 8. Set `EPOCHS` and optionally choose a successful measured batch size. The notebook starts at batch size 1, considers 2 and 4 with sufficient headroom, and favors the smallest batch within 10% of the fastest measured Train epoch. The chosen validation interval targets one validation second per three training seconds. The default optimizer settings, class mapping, frozen encoder, deterministic crops, full-validation mIoU and best-checkpoint selection come from the existing trainer.

**Academic decision before full training.** The encoder has ImageNet classification pretraining and the segmentation decoder is newly initialized. Obtain the supervisor’s decision on whether this satisfies the segmentation-pretraining requirement.

## Start, monitor and resume

11. Run section 9 to display **Start new GPU training**. Click it only when ready. Running all setup cells displays the controls and performs the bounded benchmark. A fresh experiment requires a new directory. Use one active Colab session per experiment.
12. Checkpoints live under `CHECKPOINT_PARENT/EXPERIMENT/`. Each completed epoch produces `latest.pt` and updates `history.csv`. A new highest full-validation mIoU publishes `best.pt`. A skipped validation epoch has blank validation columns. Section 11 displays the last completed epoch, losses, per-class IoU, mIoU, best record, and the existing training-history plot. While the trainer occupies the kernel, you can inspect the CSV from Drive.
13. After a disconnect, reconnect to a GPU, run sections **1–5** with the same paths/name, then run **9** to define the button helper and **10** to display **Resume saved GPU training**. Click **Resume**. Resume uses the saved config and weights, so sections 6–8 can be skipped. The loader reconstructs the next epoch’s deterministic crops and shuffle. The trainer restores model, optimizer, CPU/CUDA, Python and NumPy random states. The config, code identifiers and software versions must match. If Colab changed its runtime image, use the original runtime version if available.
14. The trainer stages the latest checkpoint on VM disk, streams it to a temporary sibling in Drive, flushes it, compares SHA-256 with the source, and replaces the destination only on success. Best-checkpoint copies use the same verification. A partial epoch restarts from the preceding completed epoch. If the first epoch never finished, choose a new experiment name. A verified mounted-file readback establishes the local Drive mount’s view. After a disconnect, check the persistent files from the newly mounted session.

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
