"""Model files that are downloaded on first use instead of committed."""

from __future__ import annotations

import urllib.request
from pathlib import Path

from kindred.config import MODELS

FACE_LANDMARKER = ("face_landmarker.task",
                   "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                   "face_landmarker/float16/latest/face_landmarker.task")


def ensure(model: tuple[str, str], folder: Path = MODELS) -> Path:
    name, url = model
    path = folder / name
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    print(f"Downloading {name} ...")
    urllib.request.urlretrieve(url, partial)
    partial.replace(path)
    return path
