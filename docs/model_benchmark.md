# Phase 2 laptop verification

Windows x64, Python 3.11.18, PyTorch 2.14.1+cpu and torchvision 0.29.1+cpu. The laptop has 8 GiB installed and 5.88 GiB usable. Both the synthetic architecture tests and real-data checks used CPU execution.

## Verified ImageNet initialization

The approved download of the official 553,507,836-byte checkpoint produced SHA-256 `6c64b3138f2f4fcb3bcc4cafde11619c4f440eb1631787e93a682fd88305888a`. The local Torch hub cache contains `vgg16_bn-6c64b313.pth`. Strict feature loading succeeded. With the pretrained encoder and a newly initialized decoder, one real Validation crop produced finite logits of shape [1, 3, 128, 128]. One real Train crop then completed forward, backward and AdamW update with finite gradients and cross-entropy 1.1651.

| Measurement | Result |
|---|---:|
| Train forward / backward | 0.280 / 0.242 s |
| Complete update including forward and loss | 0.579 s |
| First Train batch including loading | 0.606 s |
| First Validation batch including loading and output checks | 0.487 s |
| Process peak working set, including checkpoint loading | 846.4 MiB |
| Available physical RAM before imports / before checkpoint load | 1,122.5 / 890.6 MiB |
| Available before backward / at exit | 1,153.5 / 1,131.7 MiB |

At those batch times, 3,133 Train batches project to **32 minutes** and 8,836 Validation batches project to **72 minutes**. An epoch scheduled for full Validation would therefore be roughly **104 minutes**, before checkpoint I/O and metric overhead. The large classification checkpoint affected initialization memory. A single update established interface and gradient compatibility. Sustained resource use, segmentation quality and convergence remain unmeasured.

## Offline diagnostic

The one-batch diagnostic used seed 42, two CPU threads, one crop per batch, zero loader workers, a frozen encoder, and random initialization explicitly selected for interface testing. It ran a forward-only Validation batch and one Train forward/backward/AdamW update. It held only the current batch and the loader's bounded source cache.

| Measurement | Result |
|---|---:|
| Train forward | 0.305 s |
| Backward | 0.243 s |
| Optimizer step including forward, loss and backward | 0.605 s |
| First Train batch including data loading | 0.648 s |
| First Validation batch including data loading and finite-logit check | 0.485 s |
| Peak process working set | 449.0 MiB |
| Available physical memory before imports / after the step | 897.5 / 651.7 MiB |
| Available just before backward | 680.7 MiB |

Multiplying the observed batch times by 3,133 Train batches and 8,836 Validation batches gives approximately 34 minutes for Train and 71 minutes for a scheduled full Validation pass. These are single-batch extrapolations. They include first-batch overhead, omit checkpoint export and full metric accumulation, and do not measure sustained CPU throughput, paging or thermal throttling.

Available system memory was as low as 92 MiB earlier in the session. The diagnostic checks physical headroom before initialization, forward and backward. An observation at a safe moment does not establish that memory will remain available throughout an epoch. The Test partition was never evaluated.

## Quality checks

Ruff, compilation, dependency consistency and all 82 tests passed with the opt-in real Validation integration enabled. A Windows access error in the pre-existing pytest temporary directory was resolved using a new directory under `.cache`. The [training guide](model_training.md) includes the command. The checkpoint test reproduced the next optimizer update after restore. A separate orchestration test uses stubbed epochs to verify validation scheduling, best/latest selection and CSV export.

All 10,944 PNG paths, sizes and modification times matched the saved pre-setup inventory. The normalized split manifest SHA-256 remained `ab4eda270391929cc592d75bda0f0bf05224ffdabf170557fcbbfbacda033383`. The data implementation, manifests and architecture diagrams matched Git HEAD.
