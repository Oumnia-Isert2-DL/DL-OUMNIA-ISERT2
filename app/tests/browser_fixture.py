"""Seed only the isolated Playwright server with a known RGB/mask pair."""

import numpy as np
from PIL import Image


def synthetic():
    ids = np.full((128, 192), 2, np.uint8)
    rgb = np.full((*ids.shape, 3), [201, 205, 207], np.uint8)
    for x, y, width in [(16, 20, 46), (95, 72, 38)]:
        ids[y : y + 38, x : x + width] = 0
        rgb[y : y + 38, x : x + width] = [166, 99, 77]
    return rgb, ids


def create_app():
    from app.backend.inference import png
    from app.backend.main import app, studio
    from app.backend.schemas import ClassStat, Result
    from data_pipeline.labels import CLASS_NAMES

    rgb, ids = synthetic()
    # A third roof provides an off-axis obstacle.
    ids[48:65, 145:168] = 0
    rgb[48:65, 145:168] = [166, 99, 77]
    image = studio.install(png(Image.fromarray(rgb)), "synthetic-roofs.png")
    state = studio.get(image.id)
    studio.ids = ids
    state.stage = "complete"
    state.tiles_done = state.tiles_total
    state.result = Result(
        image=image,
        model="Synthetic test fixture",
        device="cpu",
        seconds=0,
        checkpoint_sha256="synthetic-mask",
        pixels=ids.size,
        classes=[
            ClassStat(
                id=i,
                name=name,
                pixels=int((ids == i).sum()),
                percent=100 * float((ids == i).mean()),
            )
            for i, name in enumerate(CLASS_NAMES)
        ],
    )
    return app
