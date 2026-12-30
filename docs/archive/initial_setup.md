# Aerial Image Segmentation for 5G Planning

Project by Oumnia ASRI EL KHOMSI, with collaboration through this repository.

The project aims to segment buildings, vegetation, and open areas in aerial images and use the resulting obstacle maps to support 5G network planning.

> **Historical note.** This initial plan predates Git LFS, scene-based partitions, training and Studio. For the submitted project, use the [repository guide](../../README.md) and [dataset inventory](../dataset_source.md).

## Status at initial setup

Initial repository setup only. The Potsdam RGB dataset is downloaded locally. Model development, training, evaluation, and antenna placement have not started.

## Open the project

```powershell
git clone https://github.com/Oumnia-Isert2-DL/DL-OUMNIA-ISERT2.git
cd DL-OUMNIA-ISERT2
code .
```

On the original computer, open `C:\Users\Nadelta\Documents\5G DL` directly in VS Code. The existing dataset does not need to be downloaded again.

## Dataset

Source: [wsdwJohn1231/Geo_dataset, potsdamRGB](https://huggingface.co/datasets/wsdwJohn1231/Geo_dataset/tree/main/potsdamRGB).

The dataset remains on disk under `dataset/Potsdam_Dataset/potsdamRGB/` and is excluded from Git. It contains 5,472 RGB image/mask pairs and about 2.35 GB of PNG files. See [dataset inventory and reproducible download instructions](../dataset_source.md) to set up another computer.

## Collaboration

Before changing files, run `git pull --ff-only`. Use a separate branch for each task, push that branch, and open a pull request for review. Keep datasets, credentials, environments, and generated model artifacts out of commits.

## Planned work

- Fine-tune a pretrained semantic segmentation model with at least three target classes.
- Evaluate per-class IoU and mean IoU on an appropriate held-out test set.
- Produce obstacle-density grids and discuss probable line of sight and propagation limitations.
- Add qualitative tests on imagery from Mohammedia or Casablanca.
- Select and implement one extension from the project brief.

The current downloaded subset provides `train` and `val` folders. A separate test protocol still needs to be defined. Dataset label semantics and licensing must be checked against the upstream documentation before model work or redistribution.
