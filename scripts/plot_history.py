"""Export an epoch loss and validation mIoU graph using Pillow."""

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.history.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        parser.error("No completed epochs")
    image = Image.new("RGB", (760, 440), "white")
    draw = ImageDraw.Draw(image)
    for top, keys in [(25, ["train_loss", "val_loss"]), (240, ["val_miou"])]:
        series = [[(int(r["epoch"]), float(r[k])) for r in rows if r[k]] for k in keys]
        ymax = (
            1
            if keys == ["val_miou"]
            else max([0.01] + [v for line in series for _, v in line])
        )
        draw.line([(60, top), (60, top + 140), (725, top + 140)], fill="black")
        draw.text((5, top), f"{ymax:.2f}", fill="black")
        draw.text((40, top + 133), "0", fill="black")
        for i, (key, line) in enumerate(zip(keys, series)):
            color = ["#27619d", "#a64628"][i]
            draw.text((75 + i * 130, top - 18), key, fill=color)
            points = [
                (
                    60 + (epoch - 1) * 665 / max(1, int(rows[-1]["epoch"]) - 1),
                    top + 140 - value * 140 / ymax,
                )
                for epoch, value in line
            ]
            if len(points) > 1:
                draw.line(points, fill=color, width=2)
            for x, y in points:
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
        draw.text((60, top + 146), "Epoch 1", fill="black")
        draw.text((650, top + 146), "Epoch " + rows[-1]["epoch"], fill="black")
    with args.output.open("xb") as stream:
        image.save(stream, format="PNG")


if __name__ == "__main__":
    main()
