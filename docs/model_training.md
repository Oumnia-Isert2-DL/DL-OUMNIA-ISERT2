# VGG16-BN U-Net for Potsdam

The network consumes the existing ImageNet-normalized RGB crops and returns three raw logit planes. Target IDs follow the [data preparation contract](data_preparation.md). Buildings are blue (0), trees and low vegetation green (1), and impervious roads and paving gray (2). Target 255 is ignored.

## Architecture and pretraining

| Stage | Channels × height × width for one item | Decoder concatenation channels |
|---|---|---:|
| E1 | 64 × 128 × 128 | |
| E2 | 128 × 64 × 64 | |
| E3 | 256 × 32 × 32 | |
| E4 | 512 × 16 × 16 | |
| Bottleneck | 512 × 8 × 8 | |
| D4 with E4 | 256 × 16 × 16 | 768 |
| D3 with E3 | 128 × 32 × 32 | 384 |
| D2 with E2 | 64 × 64 × 64 | 192 |
| D1 with E1 | 32 × 128 × 128 | 96 |
| Head | 3 × 128 × 128 | |

The encoder uses torchvision's VGG configuration D with BatchNorm, all 13 convolutions, and the first four pooling layers. Only convolutional features are instantiated. The official VGG16_BN_Weights.IMAGENET1K_V1 checkpoint also contains large classifier tensors that temporarily increase host memory during initial deserialization. The loader checks the official SHA-256 prefix and strictly loads feature tensors from the local Torch hub cache.

Each decoder stage upsamples with a biased 2 × 2 stride-2 transposed convolution, concatenates its matching skip, then applies two bias-free padded 3 × 3 convolutions, each followed by BatchNorm and ReLU. A biased 1 × 1 head produces logits. The measured parameter counts match the diagram in every group.

| Group | Parameters | Initial state |
|---|---:|---|
| Encoder | 14,723,136 | Frozen |
| Decoder and head | 3,832,259 | Trainable |
| Total | 18,555,395 | |

**Academic requirement to resolve before full training.** The encoder was pretrained for ImageNet classification. The decoder and segmentation head are newly initialized. A strict requirement for segmentation-pretrained weights remains open and needs a decision from the project supervisor.

## Run configuration

Run commands from the project root. The defaults in `configs/training.json` use one crop per batch, zero workers and two CPU threads. The initial AdamW learning rate of 0.0003 is a starting point for the new decoder. Weight decay of 0.01 provides mild regularization. Ten epochs bound this initial experiment, seed 42 matches Data Preparation, and full Validation runs every second epoch and at the final epoch. These are initial choices without tuning results.

Encoder BatchNorm stays in evaluation mode throughout training. The default empty `trainable_stages` freezes every encoder parameter. For a separate fine-tuning experiment, select stage numbers 1 through 5 in the config before constructing the optimizer. Stage 5 is the bottleneck. Start a distinct run when changing this setting.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-ci.txt
& $py -m pip check
& $py -m ruff check .
& $py -m compileall -q data_pipeline segmentation scripts tests
& $py -m pytest -q -p no:cacheprovider --basetemp ".cache/pytest-$([guid]::NewGuid())"
& $py -m scripts.smoke_model --parameters
& $py -m scripts.smoke_model
```

The parameter command uses metadata-only tensors. The smoke command reads one real Validation batch for inference, then performs one real Train update in memory and discards the model. Use `--offline` for a random-initialization diagnostic. The training entry point always requires verified cached weights for a fresh run. To include the opt-in real-data integration test, set `$env:POTSDAM_MODEL_INTEGRATION='1'` before pytest. CI uses synthetic inputs and offline initialization.

### Future training commands

```powershell
& $py -m scripts.train --config configs/training.json --run runs/vgg16bn-baseline
& $py -m scripts.train --config configs/training.json --run runs/vgg16bn-baseline --resume
& $py -m scripts.plot_history runs/vgg16bn-baseline/history.csv runs/vgg16bn-baseline/history.png
```

Use the first command only when ready to launch the experiment. Fresh runs require a new directory. Resume requires its latest completed epoch, matching config, manifest content and software provenance. It restores the model, optimizer and random generator states, then reseeds the Train sampler and crops for the next epoch. An interrupted partial epoch is replayed starting from the preceding complete checkpoint. Before the first completed epoch, start a fresh run directory.

## Metrics and checkpoints

Training skips all-ignored batches before model execution, including decoder BatchNorm updates and AdamW weight decay. Both losses aggregate by valid-pixel count. Validation uses inference mode and a streaming 3 × 3 confusion matrix over the complete owned Validation grid. Per-class IoU is intersection divided by union. Classes with zero union are blank and excluded from that epoch's mean. Empty supervised partitions raise an error. The training entry point iterates only Train and Validation.

The latest checkpoint is replaced atomically after each epoch. It contains weights, optimizer, completed epoch, history, best epoch, config, RNG state and provenance. Full Validation mIoU selects the best checkpoint, retaining the earlier epoch on ties. CSV history is rebuilt from the authoritative latest checkpoint on resume, including recovery after an interrupted export. Skipped Validation epochs have blank metric columns. Epoch duration covers data loading, training and scheduled validation, before checkpoint export. The run lock prevents simultaneous writers.

## CPU feasibility

See the [laptop benchmark and verification record](model_benchmark.md) for measured timings, memory and limits.
