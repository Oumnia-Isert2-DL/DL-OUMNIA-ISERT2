"""Local Studio HTTP API. Run one uvicorn worker per workstation."""

import asyncio
import io
import re
from contextlib import asynccontextmanager
from typing import Literal
from urllib.parse import quote

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from PIL import Image
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles

from app.backend.inference import ASSETS, MAX_BYTES, ROOT, Studio, png
from app.backend.schemas import Export, Health, ImageInfo, Status
from app.backend.science import Science, science

studio = Studio()


@asynccontextmanager
async def lifespan(app):
    studio.initialize()
    yield


app = FastAPI(
    title="5G Planning Studio",
    version="1.0",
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
            for port in (5173, 8765)
        }
    ):
        return Response(status_code=403)
    response = await call_next(request)
    if request.url.path.startswith("/api/scenes"):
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


@app.get("/api/examples/{release}/{example}")
def example(
    release: Literal["v1", "v2.1"],
    example: str,
    panel: Literal["rgb", "gt", "prediction", "overlay", "all"] = "all",
):
    if example not in science().reports[release]["examples"]:
        raise HTTPException(404, "Unknown archived example.")
    path = ROOT / "experiments" / release / "test" / (example + ".png")
    if panel == "all":
        return FileResponse(path)
    idx = ["rgb", "gt", "prediction", "overlay"].index(panel)
    with Image.open(path) as sheet:
        return Response(
            png(sheet.crop((128 * idx, 24, 128 * (idx + 1), 152))),
            media_type="image/png",
        )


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
        return await asyncio.to_thread(studio.install, raw.getvalue(), safe or "image")
    finally:
        studio.busy.release()


@app.post("/api/demo", status_code=201)
def demo() -> ImageInfo:
    studio.reserve()
    try:
        return studio.install(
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
