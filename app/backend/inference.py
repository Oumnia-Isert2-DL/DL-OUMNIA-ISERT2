"""One CPU model, one native-resolution scene and one active operation per server."""

import csv
import hashlib
import io
import json
import logging
import math
import os
import threading
import time
import uuid
import zipfile
from pathlib import Path

import numpy as np
import torch
from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError

from app.backend import elevation
from app.backend.schemas import ClassStat, Health, ImageInfo, Result, Status
from data_pipeline.labels import CLASS_COLORS, CLASS_NAMES
from data_pipeline.visualize import colorize_mask
from segmentation.evaluation import load_best, predict
from segmentation.image_viewer import stitch

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "app/assets"
RELEASE = ROOT / "models/releases/v2.1"
MAX_BYTES = 12 * 1024**2
MAX_PIXELS = 4_194_304
MAX_SIDE = 8192
RECOVERY = 'Run git lfs pull --include="models/releases/v2.1/best.pt" --exclude="" and restart Studio.'


def png(image):
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def decode(raw):
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in {"PNG", "JPEG"} or getattr(im, "n_frames", 1) != 1:
                raise HTTPException(415, "Choose a single-frame PNG or JPEG image.")
            if im.width * im.height > MAX_PIXELS or max(im.size) > MAX_SIDE:
                raise HTTPException(
                    413, "Image exceeds 4,194,304 pixels or 8,192 pixels on one side."
                )
            im.verify()
        with Image.open(io.BytesIO(raw)) as im:
            return im.convert("RGB")
    except (
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
        Image.DecompressionBombError,
    ) as exc:
        raise HTTPException(
            422, "Image could not be decoded. Choose a valid PNG or JPEG."
        ) from exc


class Studio:
    def __init__(self):
        self.busy = threading.Lock()
        self.status: Status | None = None
        self.original = (None, b"")
        self.reference = None
        self.ids = None
        self.model = None
        self.model_loads = 0
        self.info = {}
        self.error = None

    def initialize(self):
        if self.model is not None:
            return
        try:
            record = json.loads((RELEASE / "release.json").read_bytes())
            weight = RELEASE / "best.pt"
            if weight.stat().st_size != record["size_bytes"]:
                raise ValueError("Incomplete weights or Git LFS pointer.")
            with weight.open("rb") as stream:
                if (
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    != record["sha256"]
                ):
                    raise ValueError("Incorrect release checksum.")
            torch.set_num_threads(min(4, os.cpu_count() or 1))
            model, info = load_best(
                weight, ROOT / "configs/data/splits.json", release="v2.1"
            )
            if (info["checkpoint_sha256"], info["epoch"]) != (
                record["sha256"],
                record["epoch"],
            ):
                raise ValueError("Release fingerprint or selected epoch differs.")
            self.model, self.info = model, info
            self.model_loads += 1
            self.error = None
        except (OSError, ValueError, RuntimeError, KeyError, EOFError) as exc:
            self.error = f"V2.1 unavailable. {RECOVERY}"
            logging.getLogger(__name__).warning("Model initialization failed: %s", exc)

    def health(self):
        return Health(
            available=self.model is not None,
            device="cpu",
            model="V2.1",
            app_version="V3.0.5",
            model_loads=self.model_loads,
            error=self.error,
        )

    def reserve(self, *, timeout=0):
        if not self.busy.acquire(timeout=timeout):
            raise HTTPException(
                409, "Studio is processing another operation. Please wait."
            )

    def install(self, raw, filename):
        im = decode(raw)
        is_demo = elevation.matches(im)
        reference = elevation.load(is_demo)
        info = ImageInfo(
            id=uuid.uuid4().hex,
            filename=filename,
            width=im.width,
            height=im.height,
            bytes=len(raw),
            potsdam_demo=is_demo,
            reference_available=reference is not None,
        )
        original = png(im)
        self.reference = reference
        self.original, self.ids = (info.id, original), None
        self.status = Status(
            image=info,
            stage="ready",
            tiles_done=0,
            tiles_total=math.ceil(im.width / 128) * math.ceil(im.height / 128),
        )
        return info

    def get(self, scene):
        state = self.status
        if state is None or state.image.id != scene:
            raise HTTPException(
                404, "This scene is no longer active. Open an image again."
            )
        return state

    @torch.inference_mode()
    def run(self, state):
        try:
            state.stage = "predicting"
            start = time.perf_counter()
            with Image.open(io.BytesIO(self.original[1])) as im:
                rgb = np.asarray(im)

            def tile(batch):
                output = predict(self.model, batch)
                state.tiles_done += 1
                return output

            ids = stitch(rgb, tile)
            seconds = time.perf_counter() - start
            state.stage = "summarizing"
            self.ids = ids.numpy()
            counts = np.bincount(self.ids.ravel(), minlength=3)
            state.result = Result(
                image=state.image,
                model="V2.1",
                device="cpu",
                seconds=seconds,
                checkpoint_sha256=self.info["checkpoint_sha256"],
                pixels=ids.numel(),
                classes=[
                    ClassStat(
                        id=i,
                        name=name,
                        pixels=int(counts[i]),
                        percent=100 * counts[i] / ids.numel(),
                    )
                    for i, name in enumerate(CLASS_NAMES)
                ],
            )
            state.stage = "complete"
        except Exception:
            logging.getLogger(__name__).exception("Inference failed")
            self.ids = None
            state.error = "Inference failed. Check the local server log and try again."
            state.stage = "error"
        finally:
            self.busy.release()

    def export(self, state, kind, opacity, visible):
        if state.result is None or self.ids is None:
            raise HTTPException(409, "Run segmentation first.")
        result = state.result
        stem = Path(state.image.filename).stem

        def artifact(name):
            if name == "raw":
                return png(Image.fromarray(self.ids)), "png", "image/png"
            if name in {"color", "overlay"}:
                if name == "color":
                    layer = Image.fromarray(
                        np.asarray(CLASS_COLORS, dtype=np.uint8)[self.ids]
                    )
                else:
                    rgba = colorize_mask(self.ids)
                    alpha = np.array(
                        [
                            round(opacity * 255) if visible & (1 << i) else 0
                            for i in range(3)
                        ],
                        np.uint8,
                    )
                    rgba[:, :, 3] = alpha[self.ids]
                    with Image.open(io.BytesIO(self.original[1])) as base:
                        layer = Image.alpha_composite(
                            base.convert("RGBA"), Image.fromarray(rgba)
                        ).convert("RGB")
                return png(layer), "png", "image/png"
            if name == "csv":
                buf = io.StringIO(newline="")
                writer = csv.writer(buf)
                writer.writerow(["class_id", "class", "pixel_count", "percent"])
                writer.writerows(
                    (c.id, c.name, c.pixels, c.percent) for c in result.classes
                )
                return buf.getvalue().encode(), "csv", "text/csv"
            metadata = result.model_dump()
            metadata["overlay"] = {
                "opacity": opacity,
                "visible_class_ids": [i for i in range(3) if visible & 1 << i],
            }
            return json.dumps(metadata, indent=2).encode(), "json", "application/json"

        if kind == "zip":
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as archive:
                for name in ("raw", "color", "overlay", "csv", "json"):
                    content, ext, _ = artifact(name)
                    archive.writestr(f"{stem}_{name}.{ext}", content)
            return buf.getvalue(), f"{stem}_results.zip", "application/zip"
        content, ext, mime = artifact(kind)
        return content, f"{stem}_{kind}.{ext}", mime
