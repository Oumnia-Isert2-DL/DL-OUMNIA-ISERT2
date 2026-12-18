from typing import Literal

from pydantic import BaseModel

Stage = Literal["ready", "queued", "predicting", "summarizing", "complete", "error"]
Export = Literal["raw", "color", "overlay", "csv", "json", "zip"]


class Health(BaseModel):
    available: bool
    device: str
    model: str
    model_loads: int
    app_version: str
    error: str | None


class ImageInfo(BaseModel):
    id: str
    filename: str
    width: int
    height: int
    bytes: int
    potsdam_demo: bool = False
    reference_available: bool = False


class ClassStat(BaseModel):
    id: int
    name: str
    pixels: int
    percent: float


class Result(BaseModel):
    image: ImageInfo
    model: str
    checkpoint_sha256: str
    device: str
    pixels: int
    seconds: float
    classes: list[ClassStat]


class Status(BaseModel):
    image: ImageInfo
    stage: Stage
    tiles_done: int
    tiles_total: int
    result: Result | None = None
    error: str | None = None
