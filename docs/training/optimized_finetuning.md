# V2.1 Colab runbook

This experiment starts once from `models/releases/v1/best.pt`. The trainer verifies the release checksum and split manifest, copies every encoder, decoder and head tensor, and creates fresh AdamW, scheduler and AMP scaler state. The previous V2 run peaked at 77.8679% Validation mIoU in epoch 8. The released V1 benchmark is 78.7675%. The completed experiment selected epoch 23. The preserved training evidence and final Test results are in the [release audit](../release_audit.md). The steps below describe the original Colab workflow.

## Launch the single experiment

1. Open Colab and choose **File → Upload notebook**. Select `notebooks/train_optimized_colab.ipynb`. Choose **Runtime → Change runtime type → T4 GPU**, or another available CUDA GPU.
2. Run the first code cell and mount Drive. Place the existing dataset archive at `MyDrive/5G DL/Potsdam_Dataset.zip`. For a private repository, enable the cell's `private_repository` option and grant this notebook access to the existing Colab secret `GITHUB_TOKEN` before running checkout.
3. Run checkout and dataset setup. The notebook checks out a pinned project revision, applies its SHA-256-checked V2.1 source bundle, and uses the released V1 weights from Git LFS or the verified baseline Drive copy. The dataset setup opens and checks only Train and Validation image/mask members against the manifest.
4. For a new run, execute the memory-check cell. Its disposable CUDA process tries a logical batch of 32 with AMP, gradients and AdamW state. It tries smaller physical batches only after OOM or exceeding 85% of the available memory budget. A fresh training process uses the first safe size and accumulates to 32.
5. Run the controls cell and click **Start** once. The trainer first evaluates the V1 initialization over all Validation crops. Keep the runtime connected and use a single active runtime for this Drive folder. The subprocess prints a record after every completed epoch. Run the last cell to view the summary and completed training plot.

All outputs go to `/content/drive/MyDrive/5G DL/checkpoints/vgg16bn-finetune-v21/`. Start requires a new run directory. An exclusive `.training.lock` protects a running trainer. A lock file can remain after its process exits. Leave the file in place.

## Stop after the current epoch

Click **Stop after current epoch** alongside **Start** and **Resume**. Keep the runtime connected until the trainer reports the saved epoch and the launch buttons become available again. Training finishes that epoch, runs Validation and monitoring, applies the usual best-checkpoint selection, and publishes checkpoints and history before releasing the lock. A request during initial setup takes effect after the first training epoch. A request during epoch 40 completes the run normally.

Click **Resume** in the same controls to continue at the next epoch. Each launch gets a fresh stop request file local to its Colab runtime.

## Resume the same run

Reopen the same notebook on a GPU with enough memory for the saved physical batch. Run the first three setup cells, skip the memory check, execute the controls cell and click **Resume**. The updated notebook also accepts the original V2.1 bundle for existing checkpoints. Resume checks the integration hash, source revision, dataset identity, configuration and package provenance. It restores model tensors, AdamW moments, scheduler position, AMP scaler, epoch history and RNG states. An interrupted epoch replays from the preceding completed epoch. An interruption during initial validation can resume from V1 using the saved config. Resume after epoch 40 regenerates the final report and plot without another optimizer update.

## What the run measures

- All 18,555,395 parameters train. Encoder BatchNorm uses the saved running statistics and learns its affine parameters. Decoder BatchNorm uses the physical microbatch statistics.
- Peak learning rates for encoder stages 1–5 are 1e-6, 2e-6, 4e-6, 8e-6 and 1e-5. The decoder and head peak at 3e-5. AdamW applies weight decay of 0.001 to convolution weights. Biases and normalization affine parameters receive zero decay. Gradients are unscaled and clipped to norm 1 before each optimizer update.
- All groups use the same epoch schedule. Epochs 1–3 use 10%, 55% and 100% of peak. Epochs 4–40 follow cosine decay to 1%. Validation scores only determine which checkpoints to retain. The loop runs through epoch 40.
- Each logical update uses 32 images. Seeded reshuffling changes which incomplete tail is dropped each epoch. Train-only brightness and contrast vary by ±15%, saturation by ±10%. Independent blur and noise each have a 10% probability. Blur sigma spans 0.3–0.8 pixels and noise sigma spans 0.005–0.02 on the unit intensity scale. The RGB transform follows synchronized crop/flips/rotations and precedes ImageNet normalization.
- CE uses the ordinary valid-pixel mean. Soft Dice uses FP32 probabilities over three classes, averages classes present in each target image, and weights images by their valid area. Both terms exclude ID 255. This definition preserves the loss weighting when a logical batch is split. The objective is their equal-weight mean. Use the CE column for historical CE-only comparisons.
- Each epoch evaluates all Validation crops and the same 128 seeded, unaugmented Train crops. The monitoring-minus-Validation mIoU measures a sample-based generalization gap. Seeds and checkpoint restoration reproduce the sample order and schedule. CUDA warning-only determinism permits nondeterministic kernels, and decoder BatchNorm can produce different updates across physical batch sizes.

## Checkpoints and reports

| Artifact | Meaning |
| --- | --- |
| `initial.pt` | Original V1 weights, evaluated as epoch 0 |
| `best_finetuned.pt` | Highest Validation mIoU among completed epochs 1–40 |
| `best.pt` | Overall Validation selection. V1 stays selected until a fine-tuned epoch beats both the measured initialization and the archived V1 score. Ties keep the earlier checkpoint |
| `latest.pt` | Last completed epoch with complete training and RNG state |
| `epoch_metrics.json` | Per-epoch training, monitoring and Validation losses, class IoUs, gap, 12 learning rates, elapsed epoch time and winning epochs |
| `validation_summary.json` | Completion count, initial and selected mIoU, best fine-tuned mIoU, winning epochs and selected per-scene Validation metrics |
| `history.csv` and `training.png` | Compact epoch history and completed comparison plots including the released V1 baseline |

An overall epoch of 0 at completion means V2.1 did not improve on V1. The best fine-tuned epoch remains available separately.

## After epoch 40

For final evaluation, upload this checkout's `results/colab_evaluation.zip` to `MyDrive/5G DL/` and upload `notebooks/test_colab.ipynb` to Colab. Regenerate the ZIP locally with `python -m scripts.pack_evaluation` if necessary. Choose `v2.1` in the release selector. The notebook checks the completed 40-epoch summary against `best.pt` and writes the evaluation under this experiment’s `test_results/`.

For local viewing, copy the selected `best.pt` and its matching `test_results/` into `checkpoints/vgg16bn-finetune-v21/`. Open `notebooks/test_visualization.ipynb` and set `release = "v2.1"`. The existing Potsdam viewer and qualitative Casablanca **External Image** option use the selected checkpoint.
