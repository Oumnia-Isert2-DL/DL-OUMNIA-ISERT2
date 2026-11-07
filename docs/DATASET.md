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

## Storage decision

The dataset is excluded using `/dataset/` in `.gitignore`. It remains available locally for later development. The first push contains project documentation and Git configuration files only.

No PNG exceeds 1 MiB, but thousands of binary files would add about 2.35 GB before Git packing. GitHub recommends repositories ideally stay under 1 GB and strongly recommends under 5 GB. Regular Git warns above 50 MiB per file and blocks files above 100 MiB: [GitHub limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).

If hosting a dataset copy in GitHub becomes necessary, review upstream redistribution terms and the repository owner's LFS allowance first, then track dataset PNGs with [Git LFS](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage) before adding them. Do not add the existing download cache.

## Evaluation note

Only `train` and `val` splits are present locally. A held-out test strategy, class mapping, and any grouping needed to avoid spatial overlap between evaluation splits remain future work. No class mapping or performance claim is established by this initial setup.
