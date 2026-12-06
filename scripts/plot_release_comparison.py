"""Render release figures from archived Test reports. Run from the project root."""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

ROOT = Path("experiments")
COLORS = ("#576779", "#096A76")


def main():
    reports = [json.loads((ROOT / version / "test/metrics.json").read_bytes()) for version in ("v1", "v2.1")]
    first, second = reports
    scenes = sorted(first["per_scene"])
    for field in ("scenes", "manifest_sha256_lf", "class_order", "valid_pixels", "crops"):
        if first[field] != second[field]:
            raise ValueError(f"Test population differs in {field}")
    out = ROOT / "comparison"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "potsdam", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    for name, title, labels, values in [
        ("global", "Segmentation on the Potsdam Test partition",
         ["Buildings IoU", "Vegetation IoU", "Roads / paved IoU", "Mean IoU", "Pixel accuracy"],
         [[*[r["iou"][k] for k in first["class_order"]], r["miou"], r["pixel_accuracy"]] for r in reports]),
        ("scenes", "Mean IoU by held-out Potsdam scene", scenes,
         [[r["per_scene"][s]["miou"] for s in scenes] for r in reports]),
    ]:
        fig, ax = plt.subplots(figsize=(9.2, 4.8), layout="constrained")
        y = np.arange(len(labels))
        for i, series in enumerate(values):
            bars = ax.barh(y + (i - .5) * .37, np.asarray(series) * 100, height=.32,
                           color=COLORS[i], label=("V1 · epoch 15", "V2.1 · epoch 23")[i])
            ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
        ax.set(yticks=y, yticklabels=labels, xlim=(0, 105), xlabel="Score (%)")
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.2)
        ax.set_title(title, loc="left", fontweight="bold", pad=12)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncols=2, frameon=False)
        dest = out / f"{name}.svg"
        fig.savefig(dest, metadata={"Date": None})
        # Keep generated SVG path coordinates clean in Git diffs.
        lines = dest.read_bytes().splitlines()
        dest.write_bytes(b"\n".join(line.rstrip() for line in lines) + b"\n")
        plt.close(fig)


if __name__ == "__main__":
    main()
