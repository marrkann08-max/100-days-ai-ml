"""Discover locally connected cameras and microphones.

Cameras are found by probing OpenCV indices (DirectShow on Windows, V4L2 on
Linux, AVFoundation on macOS). Microphones come from PortAudio through
sounddevice, which also reports their native sample rates.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass

import cv2


@dataclass
class Device:
    kind: str           # camera | microphone | speaker
    index: int
    name: str
    detail: str = ""

    def to_dict(self) -> dict:
        return {"kind": self.kind, "index": self.index, "name": self.name, "detail": self.detail}


def camera_backend() -> int:
    system = platform.system()
    if system == "Windows":
        return cv2.CAP_DSHOW
    if system == "Darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_V4L2


def list_cameras(max_index: int = 5) -> list[Device]:
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, camera_backend())
        try:
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    h, w = frame.shape[:2]
                    fps = cap.get(cv2.CAP_PROP_FPS) or 0
                    found.append(Device("camera", i, f"camera {i}", f"{w}x{h} @ {fps:.0f} fps"))
        finally:
            cap.release()
    return found


def list_audio() -> list[Device]:
    try:
        import sounddevice as sd
    except OSError:          # PortAudio missing (e.g. a bare CI container)
        return []
    devices = []
    for i, d in enumerate(sd.query_devices()):
        rate = f"{d['default_samplerate']:.0f} Hz"
        if d["max_input_channels"] > 0:
            devices.append(Device("microphone", i, d["name"], f"{d['max_input_channels']} ch, {rate}"))
        if d["max_output_channels"] > 0:
            devices.append(Device("speaker", i, d["name"], f"{d['max_output_channels']} ch, {rate}"))
    return devices


def list_all(max_cameras: int = 5) -> list[Device]:
    return list_cameras(max_cameras) + list_audio()
