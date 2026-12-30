# Potsdam RGB dataset

## Source and revision

- Repository: [wsdwJohn1231/Geo_dataset](https://huggingface.co/datasets/wsdwJohn1231/Geo_dataset)
- Selected directory: `potsdamRGB/`
- Downloaded revision recorded in the local Hugging Face metadata: `a04586162b90dffd44dafa01fc558f4427682302`
- Local destination relative to the project root: `dataset/Potsdam_Dataset/`

## Local inventory

| Directory | PNG files | Bytes |
| --- | ---: | ---: |
| `potsdamRGB/img_dir/train` | 3,456 | 1,465,383,155 |
| `potsdamRGB/ann_dir/train` | 3,456 | 17,553,369 |
| `potsdamRGB/img_dir/val` | 2,016 | 857,791,581 |
| `potsdamRGB/ann_dir/val` | 2,016 | 10,485,082 |
| Total | 10,944 | 2,351,213,187 |

The surrounding download cache and operating system files bring the original local folder to 2,367,691,145 bytes (about 2.37 GB / 2.21 GiB). Cache files are not part of the dataset inventory and are not versioned.

## Reproduce the download on another computer

Run these commands from the project root with Python installed:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install huggingface_hub
.\.venv\Scripts\hf.exe download wsdwJohn1231/Geo_dataset --repo-type dataset --revision a04586162b90dffd44dafa01fc558f4427682302 --include "potsdamRGB/**" --local-dir "dataset/Potsdam_Dataset"
```

This selects the dataset subset at a fixed revision, rather than downloading every directory in the source repository. It preserves the upstream directory structure and creates local Hugging Face metadata under `.cache/`. See the [official download guide](https://huggingface.co/docs/huggingface_hub/guides/download).

If the data is already present on this computer, keep it in place; these commands are for collaborators or another machine. Downloading requires an internet connection and enough free disk space.

## Repository storage and evaluation

Git LFS tracks the 10,944 PNGs under `dataset/Potsdam_Dataset/potsdamRGB/`. The Hugging Face download above is an alternative to materializing the LFS files. Use only one source in a given checkout. Keep caches local and check the upstream terms before redistributing imagery.

The original folders indicate storage only. The [fixed manifest](../configs/data/splits.json) assigns scenes to training, validation, test and buffer groups. See [preparation](data_preparation.md) for the mapping and overlap rules.
