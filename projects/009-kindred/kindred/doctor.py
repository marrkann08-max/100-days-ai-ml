"""``python -m kindred doctor``: check everything a live session needs, before the resident sits down.

Each check returns (ok, label, detail). Nothing here changes any state.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

from kindred.config import Settings

PACKAGES = {
    "numpy": "numpy", "opencv-python": "cv2", "pymongo": "pymongo", "cryptography": "cryptography",
    "websockets": "websockets", "mediapipe": "mediapipe", "faster-whisper": "faster_whisper",
    "sounddevice": "sounddevice", "pyttsx3": "pyttsx3",
}


@dataclass
class Check:
    ok: bool
    label: str
    detail: str
    required: bool = True


def check_python() -> Check:
    ok = sys.version_info >= (3, 12)
    return Check(ok, "Python 3.12+", sys.version.split()[0])


def check_packages() -> list[Check]:
    out = []
    for dist, module in PACKAGES.items():
        found = importlib.util.find_spec(module) is not None
        out.append(Check(found, f"package {dist}", "installed" if found else "missing: pip install -r requirements.txt"))
    return out


def check_mongo(settings: Settings) -> Check:
    try:
        from kindred.storage.store import MongoStore

        ok = MongoStore(settings).ping()
    except Exception as exc:  # noqa: BLE001 - any failure means "not reachable"
        return Check(False, "MongoDB", f"{type(exc).__name__}: {exc}"[:90])
    return Check(ok, "MongoDB", settings.mongo_uri if ok else f"not reachable at {settings.mongo_uri}: docker compose up -d")


def check_language_model(settings: Settings) -> Check:
    if settings.llm_url:
        return Check(True, "language model", f"{settings.llm_model or 'default model'} at {settings.llm_url}", required=False)
    return Check(True, "language model", "no endpoint set: the offline backend will be used (set KINDRED_LLM_URL)",
                 required=False)


def check_key(settings: Settings) -> Check:
    if settings.field_key:
        return Check(True, "transcript key", "from KINDRED_FIELD_KEY")
    exists = Path(settings.key_file).exists()
    return Check(True, "transcript key", "key file present" if exists else "will be created on first use")


def check_devices() -> list[Check]:
    try:
        from kindred.capture.devices import list_all

        devices = list_all()
    except Exception as exc:  # noqa: BLE001
        return [Check(False, "devices", f"could not list devices: {exc}"[:90])]
    out = []
    for kind in ("camera", "microphone", "speaker"):
        n = sum(d.kind == kind for d in devices)
        out.append(Check(n > 0, f"{kind}s", f"{n} found"))
    return out


def run_all(settings: Settings, devices: bool = True) -> list[Check]:
    checks = [check_python(), *check_packages(), check_mongo(settings), check_key(settings), check_language_model(settings)]
    if devices:
        checks += check_devices()
    return checks


def report(checks: list[Check]) -> tuple[str, int]:
    """Text report and exit code (1 if any required check failed)."""
    lines = []
    for c in checks:
        mark = "ok " if c.ok else ("!! " if c.required else "-- ")
        lines.append(f"  {mark} {c.label:<22} {c.detail}")
    failed = [c for c in checks if not c.ok and c.required]
    lines.append("")
    lines.append("ready for a live session" if not failed else f"{len(failed)} problem(s) to fix before a live session")
    return "\n".join(lines), 1 if failed else 0
