"""Local Studio HTTP API. Run one uvicorn worker per workstation."""

import asyncio
import io
import math
import re
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import quote

import numpy as np
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    HTTPException,
    Query,
    Request,
    Response,
)
from fastapi.responses import FileResponse
from PIL import Image
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles

from app.backend import density, heights, los, placement
from app.backend.inference import ASSETS, MAX_BYTES, ROOT, Studio
from app.backend.schemas import Export, Health, ImageInfo, Status
from app.backend.science import Science, science
from app.backend.visibility import AssumedGeometry

studio = Studio()


@asynccontextmanager
async def lifespan(app):
    studio.initialize()
    yield


app = FastAPI(
    title="5G Planning Studio",
    version="3.0.3",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
)


@app.middleware("http")
async def local_only(request: Request, call_next):
    origin = request.headers.get("origin")
    if (
        request.method not in ("GET", "HEAD")
        and origin
        and origin
        not in {
            f"http://{host}:{port}"
            for host in ("127.0.0.1", "localhost")
            for port in (5173, request.url.port or 80)
        }
    ):
        return Response(status_code=403)
    response = await call_next(request)
    if request.url.path.startswith("/api/scenes") or request.url.path == "/api/active":
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/health")
def health() -> Health:
    return studio.health()


@app.get("/api/science")
def evidence() -> Science:
    return science()


@app.get("/api/overview.jpg")
def overview():
    return FileResponse(ASSETS / "potsdam-overview.jpg")


@app.get("/api/demo-image")
def demo_preview():
    return FileResponse(ASSETS / "demo.png")


@app.get("/api/dataset/{partition}")
def dataset_example(partition: Literal["train", "val", "test"]):
    return FileResponse(ROOT / "docs/data_examples" / (partition + ".png"))


@app.get("/api/diagrams/{name}/{fmt}")
def diagram(
    name: Literal["architecture", "workflow", "toolchain"],
    fmt: Literal["xml", "svg"],
    download: bool = False,
):
    originals = {
        "architecture": "VGGNET Architecture.xml",
        "workflow": "Segmentation_Workflow.drawio.xml",
        "toolchain": "workflow-preview.svg",
    }
    if name == "toolchain" and fmt == "xml":
        raise HTTPException(404, "The toolchain overview was archived as SVG.")
    path = (
        ROOT / "docs/diagrams" / originals[name]
        if fmt == "xml" or name == "toolchain"
        else ASSETS / (name + ".svg")
    )
    return FileResponse(
        path,
        media_type="image/svg+xml" if fmt == "svg" else "application/xml",
        filename=path.name if download else None,
    )


@app.get("/api/active")
def active() -> Status | None:
    return studio.status


def density_grid(scene, size, low, mid, high, wb, wv, wp):
    state = studio.get(scene)
    if state.stage != "complete" or studio.ids is None:
        raise HTTPException(409, "Complete segmentation before analyzing density.")
    if not 0 < low < mid < high < 100:
        raise HTTPException(422, "Thresholds must satisfy 0 < low < mid < high < 100.")
    if not 0 <= wp <= wv <= wb <= 1:
        raise HTTPException(422, "Require 0 ≤ paved ≤ vegetation ≤ buildings ≤ 1.")
    settings = density.Settings(
        size=size, low=low, mid=mid, high=high, wb=wb, wv=wv, wp=wp
    )
    return density.analyze(studio.ids, settings), state.result


@app.get("/api/scenes/{scene}/density")
def density_stats(
    scene: str,
    size: int = Query(64, ge=8, le=1024),
    low: float = 25,
    mid: float = 50,
    high: float = 75,
    wb: float = 1.0,
    wv: float = 0.4,
    wp: float = 0.0,
) -> density.Grid:
    studio.reserve()
    try:
        grid, _ = density_grid(scene, size, low, mid, high, wb, wv, wp)
        return grid
    finally:
        studio.busy.release()


@app.get("/api/scenes/{scene}/density/{kind}")
def density_export(
    scene: str,
    kind: density.Kind,
    mode: density.Mode = "weighted",
    size: int = Query(64, ge=8, le=1024),
    low: float = 25,
    mid: float = 50,
    high: float = 75,
    wb: float = 1.0,
    wv: float = 0.4,
    wp: float = 0.0,
    opacity: float = Query(0.65, ge=0, le=1),
    lines: bool = False,
    line_opacity: float = Query(0.35, ge=0, le=1),
):
    studio.reserve()
    try:
        grid, result = density_grid(scene, size, low, mid, high, wb, wv, wp)
        out, ext, mime = density.serialize(
            grid, result, studio.original[1], kind, mode, opacity, lines, line_opacity
        )
        name = f"{Path(result.image.filename).stem}_density_{size}_{kind}.{ext}"
        return Response(
            out,
            media_type=mime,
            headers={
                "Content-Disposition": "attachment; filename*=UTF-8''" + quote(name)
            },
        )
    finally:
        studio.busy.release()


@lru_cache(maxsize=1)
def survey_for(scene):
    with Image.open(io.BytesIO(studio.original[1])) as rgb:
        return heights.analyze(np.asarray(rgb), studio.ids)


def geometry_inputs(
    mode: Literal["2d", "height", "auto", "assumed"] = "auto",
    mount: float = Query(10, gt=0, le=1000, allow_inf_nan=False),
    receiver: float = Query(1.5, gt=0, le=1000, allow_inf_nan=False),
    building_height: float | None = Query(None, gt=0, le=1000, allow_inf_nan=False),
):
    if mode in ("2d", "height") and building_height is not None:
        raise HTTPException(422, "Building height applies only to assumed elevations.")
    return mode, mount, receiver, building_height


def geometry_for(params):
    mode, mount, receiver, building_height = params
    if mode == "2d":
        return None
    if studio.reference is not None:
        if mode == "assumed" or building_height is not None:
            raise HTTPException(
                422, "This image has verified elevations. Use auto or 2D."
            )
        mask = placement.prepare_roofs(studio.ids)[0]
        return heights.Geometry(
            mask, studio.reference, mount, receiver, original=studio.ids
        )
    if mode == "height":  # Legacy request for verified elevations only
        return None
    mask = placement.obstruction_mask(
        studio.ids, placement.prepare_roofs(studio.ids)[0]
    )
    return AssumedGeometry(
        mask, 10 if building_height is None else building_height, mount, receiver
    )


@app.get("/api/scenes/{scene}/heights/{kind}")
def building_heights(
    scene: str,
    kind: Literal["view", "inspect", "png", "csv", "json", "zip"],
    x: int | None = None,
    y: int | None = None,
):
    studio.reserve()
    try:
        state = studio.get(scene)
        if state.stage != "complete" or studio.ids is None:
            raise HTTPException(409, "Complete segmentation before inspecting heights.")
        survey = survey_for(scene)
        if kind == "inspect":
            if (
                x is None
                or y is None
                or not (0 <= x < state.image.width and 0 <= y < state.image.height)
            ):
                raise HTTPException(422, "Select a pixel in the image.")
            index = int(survey.labels[y, x])
            if index and survey.rows[index - 1]["relative_index"] is not None:
                return survey.rows[index - 1]
            return None
        product = heights.deliver(
            survey,
            studio.original[1],
            kind,
            dict(
                scene=scene,
                filename=state.image.filename,
                checkpoint_sha256=state.result.checkpoint_sha256,
            ),
        )
        if kind == "view":
            return product
        content, mime = product
        name = f"{Path(state.image.filename).stem}_heights.{kind}"
        return Response(
            content,
            media_type=mime,
            headers={
                "Content-Disposition": "attachment; filename*=UTF-8''" + quote(name)
            },
        )
    finally:
        studio.busy.release()


@app.get("/api/scenes/{scene}/los/{kind}")
def line_of_sight(
    scene: str,
    kind: Literal["view", "ray", "map", "overlay", "json", "csv", "zip"],
    x: int,
    y: int,
    radius: int | None = Query(None, ge=1, le=12000),
    step: int | None = Query(None, ge=1, le=512),
    tx: int | None = None,
    ty: int | None = None,
    params=Depends(geometry_inputs),
    opacity: float = Query(0.65, ge=0, le=1),
):
    """Trace the same native binary rays as placement from a roof or paved observer."""
    studio.reserve()
    try:
        state = studio.get(scene)
        if state.stage != "complete" or studio.ids is None:
            raise HTTPException(409, "Complete segmentation before tracing.")
        geometry = geometry_for(params)
        h, w = studio.ids.shape
        if radius is None:
            radius = math.ceil(math.hypot(w, h))
        if step is None:
            step = 8
            while (
                math.ceil(w / step) * math.ceil(h / step) * (1 + 3 * max(w, h))
                > los.MAX_VISITS
            ):
                step *= 2
        mask = (
            geometry.mask
            if geometry
            else placement.obstruction_mask(
                studio.ids, placement.prepare_roofs(studio.ids)[0]
            )
        )
        if kind == "ray":
            if tx is None or ty is None:
                raise HTTPException(422, "Supply both target coordinates.")
            return los.inspect_ray(mask, x, y, tx, ty, radius, geometry)
        ids, stats = los.analyze(mask, x, y, radius, step, geometry)
        stats.update(
            scene=scene,
            filename=state.image.filename,
            model=state.result.model,
            checkpoint_sha256=state.result.checkpoint_sha256,
        )
        product = los.deliver(ids, stats, studio.original[1], kind, opacity)
        if kind == "view":
            return product
        content, ext, mime = product
        name = f"{Path(state.image.filename).stem}_los_{kind}.{ext}"
        return Response(
            content,
            media_type=mime,
            headers={
                "Content-Disposition": "attachment; filename*=UTF-8''" + quote(name)
            },
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        studio.busy.release()


@lru_cache(maxsize=2)
def placement_evaluation(scene, params):
    # Cache both modes for comparison. The caller validates the scene
    # under the operation lock, including on a cache hit.
    if params is None:
        return placement.evaluate(studio.ids)
    geometry = geometry_for(params)
    result = placement.evaluate(studio.ids, geometry) if geometry else None
    if result is None or result["all_uncertain"]:
        fallback = placement_evaluation(scene, None).copy()
        fallback["fallback_reason"] = (
            "All sampled rays have unknown elevations."
            if result
            else "Verified metric elevations unavailable."
        )
        return fallback
    if result["recommendation"]:
        result["comparison_2d"] = placement_evaluation(scene, None)["recommendation"]
    return result


@app.get("/api/scenes/{scene}/placement/{kind}")
def antenna_placement(
    scene: str,
    kind: Literal["view", "png", "json", "csv", "zip"],
    params=Depends(geometry_inputs),
):
    studio.reserve()
    try:
        state = studio.get(scene)
        if state.stage != "complete" or studio.ids is None:
            raise HTTPException(409, "Complete segmentation before rooftop placement.")
        mode = params[0] or "auto"
        key = None if mode == "2d" else (mode, *params[1:])
        result = placement_evaluation(scene, key).copy()
        result["requested_mode"] = mode
        result.update(
            scene=scene,
            filename=state.image.filename,
            model=state.result.model,
            checkpoint_sha256=state.result.checkpoint_sha256,
        )
        if kind == "view":
            return result
        content, mime = placement.export(result, studio.original[1], kind)
        name = f"{Path(state.image.filename).stem}_antenna_placement.{kind}"
        return Response(
            content,
            media_type=mime,
            headers={
                "Content-Disposition": "attachment; filename*=UTF-8''" + quote(name)
            },
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        studio.busy.release()


def install_scene(raw, name):
    image = studio.install(raw, name)
    placement_evaluation.cache_clear()
    survey_for.cache_clear()
    return image


@app.post("/api/scenes", status_code=201)
async def upload(
    request: Request, filename: str = Query(min_length=1, max_length=200)
) -> ImageInfo:
    """Body is raw JPEG/PNG bytes. A successful upload replaces the active scene."""
    studio.reserve()
    try:
        raw = io.BytesIO()
        async for chunk in request.stream():
            if raw.tell() + len(chunk) > MAX_BYTES:
                raise HTTPException(413, "Maximum file size is 12 MiB.")
            raw.write(chunk)
        safe = re.sub(
            r"[^\w. ()-]", "_", filename.replace("\\", "/").split("/")[-1]
        ).strip(". ")
        return await asyncio.to_thread(install_scene, raw.getvalue(), safe or "image")
    finally:
        studio.busy.release()


@app.post("/api/demo", status_code=201)
def demo() -> ImageInfo:
    studio.reserve()
    try:
        return install_scene(
            (ASSETS / "demo.png").read_bytes(), science().demo["image"].split("/")[-1]
        )
    finally:
        studio.busy.release()


@app.get("/api/scenes/{scene}")
def status(scene: str) -> Status:
    return studio.get(scene)


@app.get("/api/scenes/{scene}/original")
def original(scene: str):
    active, content = studio.original
    if active != scene:
        raise HTTPException(404, "This scene is no longer active.")
    return Response(content, media_type="image/png")


@app.post("/api/scenes/{scene}/run", status_code=202)
def run(scene: str, tasks: BackgroundTasks) -> Status:
    studio.reserve()
    try:
        state = studio.get(scene)
        if studio.model is None:
            raise HTTPException(503, studio.error)
        state.stage, state.tiles_done, state.result, state.error = (
            "queued",
            0,
            None,
            None,
        )
        placement_evaluation.cache_clear()
        survey_for.cache_clear()
        tasks.add_task(studio.run, state)
        return state.model_copy()
    except Exception:
        studio.busy.release()
        raise


@app.delete("/api/scenes/{scene}", status_code=204)
def reset(scene: str):
    studio.reserve()
    try:
        studio.get(scene)
        studio.status, studio.original, studio.ids = None, (None, b""), None
        studio.reference = None
        placement_evaluation.cache_clear()
        survey_for.cache_clear()
    finally:
        studio.busy.release()
    return Response(status_code=204)


@app.get("/api/scenes/{scene}/exports/{kind}")
def export(
    scene: str,
    kind: Export,
    opacity: float = Query(0.45, ge=0, le=1),
    visible: int = Query(7, ge=0, le=7),
    download: bool = True,
):
    studio.reserve()
    try:
        content, name, mime = studio.export(studio.get(scene), kind, opacity, visible)
        headers = (
            {"Content-Disposition": "attachment; filename*=UTF-8''" + quote(name)}
            if download
            else {}
        )
        return Response(content, media_type=mime, headers=headers)
    finally:
        studio.busy.release()


dist = ROOT / "app/frontend/dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
