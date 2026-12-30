# End-to-end fine-tuning on Colab

Use `notebooks/train_finetune_colab.ipynb` for a new MVP v2 experiment. The architecture and label mapping are shared with MVP v1. The notebook checks out Git commit `2391729780fa0c1a37e3f803d78ce2ebaf9959d9` and applies its bundled SHA-256-checked v2 sources on the temporary VM. This permits using the local notebook before publishing the changes.

## Start an experiment

1. Upload the fine-tuning notebook to Colab, select a GPU runtime and connect. Run the environment cell and mount Drive. Default inputs are `MyDrive/5G DL/Potsdam_Dataset.zip` and `MyDrive/5G DL/checkpoints/vgg16bn-baseline/best.pt`. Edit the paths in setup if necessary. For a private repository enable `private_repository` and grant the notebook access to a read-only Colab secret named `GITHUB_TOKEN`. Authentication is scoped to the Git subprocess.
2. Run checkout. Git skips dataset downloads. Setup copies the existing Drive checkpoint into the temporary checkout or selectively retrieves `models/releases/v1/best.pt` through Git LFS. The loader rejects pointer files, verifies the released SHA-256, epoch 15, architecture and split manifest, and strictly loads the entire state dictionary.
3. Run dataset setup. The existing preparation helper verifies all encoded PNGs against the audit. Training uses only Train and Validation loaders, preserving crop sampling, paired augmentation, normalization and overlap ownership.
4. Run calibration. The inspection process reports the unfrozen layers, initializes AdamW and the scheduler, and evaluates the full Validation partition using v1 weights. A separate disposable CUDA process benchmarks candidate batches. Each candidate loads a fresh v1 model, takes a warm-up step and a timed step with the configured AMP, loss, clipping and optimizer. GPU synchronization brackets timing. The peak memory measurement includes both steps. The fastest measured safe batch wins. The default memory ceiling is 85% of the available GPU budget. A failed allocation or insufficient headroom ends the search. Timing covers compute and device transfers for one batch and can vary across sessions.
5. Review the initial Validation score and selected batch. Run the controls cell and click **Start** when ready. A new run requires a new directory. Its independent trainer reloads v1, repeats initial Validation at the selected batch size, and saves that result as the epoch-zero selection threshold before any training step. Calibration cannot alter its RNG, weights, optimizer, scaler or BatchNorm buffers.
6. Run the history cell after completed epochs to plot losses and Validation mIoU. The default persistent folder is `/content/drive/MyDrive/5G DL/checkpoints/vgg16bn-finetune-v2/`.

## Configuration and selection

The defaults are in `configs/finetune_v2.json`. To override settings in the bundled notebook, create `MyDrive/5G DL/finetune_overrides.json` with the keys to change, for example `{"epochs": 30, "early_stopping_patience": 8, "benchmark_batches": [1, 4, 8, 16]}`. Use a separate run folder with the prefix `vgg16bn-finetune-v2-` for another experiment. Keep the same notebook for resume.

| Setting | Initial value |
|---|---|
| Encoder stages | 1 through 5, including the bottleneck |
| Trainable encoder / decoder and head | 14,723,136 / 3,832,259 |
| Trainable total / frozen | 18,555,395 / 0 |
| AdamW rates | Encoder 0.00001, decoder and head 0.0001 |
| Weight decay / maximum gradient norm | 0.0001 / 1.0 |
| Loss | Original cross entropy, ignore index 255 |
| Schedule | ReduceLROnPlateau on full Validation mIoU, max mode, patience 3, factor 0.5 |
| Maximum epochs / stopping patience | 40 / 10 consecutive epochs without strict improvement |
| Precision / seed | CUDA mixed precision with gradient scaling / 42 |
| Candidate physical batch sizes | 1, 2, 4, 8, 16, 32, 64 |

All encoder convolution and BatchNorm affine parameters receive gradients from epoch 1. Encoder running statistics update during training and are fixed during Validation. Gradients are unscaled before clipping. The CUDA warning-only determinism policy preserves seeded data selection but permits kernels with nondeterministic numerical results.

## Checkpoints and resume

- `initial.pt` preserves the complete loaded baseline as epoch zero. `best.pt` initially contains the same candidate. Only a strictly higher full-Validation mIoU replaces it. Equal or lower scores count toward early stopping. If the baseline wins, `best_epoch` is 0.
- `latest.pt` is the authoritative completed-epoch resume state. It contains model parameters and buffers, optimizer groups and moments, scheduler, AMP scaler, best score, stopping counter, LR history, Python/NumPy/torch/CUDA RNG state, configuration, provenance and epoch history.
- `history.csv` includes training loss, validation loss, per-class IoU, mIoU and epoch time. `learning_rates.json`, `benchmark.json`, `initial_validation.json`, `config.json`, `metadata.json` and `validation_summary.json` record experiment setup and selection. Existing verified-copy and epoch-boundary publication routines write the checkpoints to Drive.

After interruption, use the same run path, notebook revision and runtime versions. Run environment, checkout and dataset setup again, skip calibration, display the buttons and click **Resume**. The child reads the saved config. Completed epochs restore optimizer, scheduler, AMP and RNG state before the next epoch. A partial epoch replays from the previous completed epoch. An initialized run interrupted before its first completed epoch starts again from the verified v1 weights. A run that reached its budget or stopping patience performs no further optimization.

## Evaluate and visualize a selected model

After fixing the final choice on Validation, upload the current `notebooks/test_colab.ipynb` to Colab. Use its matching evaluation bundle. From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.pack_evaluation
```

Upload `results/colab_evaluation.zip` when prompted or replace the previous bundle at `MyDrive/5G DL/colab_evaluation.zip`. Set `release` to `v2`. Its default input is `checkpoints/vgg16bn-finetune-v2/best.pt` under the Drive project. For a suffixed run set the experiment folder accordingly. Follow the notebook's dataset verification, synthetic and Validation checks before the final Test cell. Reports go into that experiment's own `test_results/`. The existing per-scene and global valid-pixel metrics, loss, confusion matrix and representative predictions are shared between versions. Test results are reserved for reporting.

Copy the v2 best.pt and its completed test_results folder to `checkpoints/vgg16bn-finetune-v2/` locally. From the project root:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_test --release v2
code notebooks/test_visualization.ipynb
```

The command runs a short Validation smoke check. Select the project virtual environment in VS Code, set `release = "v2"` in setup and run the notebook. The same selected model serves Validation, Test with the matching official report, and qualitative external images including Casablanca. Select `v1` to return to the verified baseline.
