"""Package the uncommitted evaluation sources and manifests for a fresh Colab VM."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

FILES = [
    "configs/data/splits.json", "docs/dataset_audit.json", "scripts/colab_data.py",
    "scripts/evaluate_test.py", "segmentation/model.py", "segmentation/__init__.py",
    "segmentation/evaluation.py", "segmentation/image_viewer.py", "segmentation/external_viewer.py",
    "data_pipeline/__init__.py", "data_pipeline/dataset.py", "data_pipeline/loaders.py",
    "data_pipeline/splits.py", "data_pipeline/visualize.py", "data_pipeline/labels.py",
    "tests/test_final_evaluation.py", "notebooks/test_visualization.ipynb",
]


def main():
    out = Path("results/colab_evaluation.zip")
    out.parent.mkdir(exist_ok=True)
    with ZipFile(out, "w") as archive:
        for name in FILES:
            archive.writestr(ZipInfo(name), Path(name).read_text(encoding="utf-8").encode(), ZIP_DEFLATED)
    print(out.resolve())


if __name__ == "__main__":
    main()
