"""Video and audio sources behind two small interfaces.

Live devices and files implement the same interface, so the session code is
identical whether it reads a webcam and microphone or a recorded test clip.
"""

from __future__ import annotations

import queue
import threading
import wave
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from kindred.capture.devices import camera_backend


class VideoSource(ABC):
    """Yields BGR frames with a timestamp in milliseconds."""

    @abstractmethod
    def read(self) -> tuple[np.ndarray, int] | None:
        """Next frame and its timestamp, or None when the source has ended."""

    def close(self) -> None:
        pass

    def describe(self) -> dict:
        return {"type": type(self).__name__}

    def __iter__(self) -> Iterator[tuple[np.ndarray, int]]:
        while (item := self.read()) is not None:
            yield item


class CameraSource(VideoSource):
    def __init__(self, index: int = 0, width: int = 640, height: int = 480, fps: int = 30):
        self.index = index
        self.cap = cv2.VideoCapture(index, camera_backend())
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        if not self.cap.isOpened():
            raise RuntimeError(f"camera {index} could not be opened")
        self._t0 = cv2.getTickCount()

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return None
        ms = int((cv2.getTickCount() - self._t0) / cv2.getTickFrequency() * 1000)
        return frame, ms

    def close(self) -> None:
        self.cap.release()

    def describe(self) -> dict:
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return {"type": "camera", "index": self.index, "resolution": f"{w}x{h}"}


class VideoFileSource(VideoSource):
    def __init__(self, path: str | Path):
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._n = 0

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return None
        ms = int(self._n * 1000 / self.fps)
        self._n += 1
        return frame, ms

    def close(self) -> None:
        self.cap.release()

    def describe(self) -> dict:
        return {"type": "file", "path": Path(self.path).name}


class AudioSource(ABC):
    """Yields mono float32 blocks in [-1, 1] at ``sample_rate``."""

    sample_rate: int = 16000

    @abstractmethod
    def blocks(self) -> Iterator[np.ndarray]:
        """Audio blocks until the source ends or is closed."""

    def close(self) -> None:
        pass

    def describe(self) -> dict:
        return {"type": type(self).__name__}


class MicrophoneSource(AudioSource):
    """Live microphone through PortAudio. A callback fills a queue; ``blocks`` drains it."""

    def __init__(self, device: int | str | None = None, sample_rate: int = 16000, block_ms: int = 30):
        import sounddevice as sd

        self.sample_rate = sample_rate
        self.device = device
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=400)
        self._stop = threading.Event()
        self._stream = sd.InputStream(device=device, channels=1, samplerate=sample_rate, dtype="float32",
                                      blocksize=int(sample_rate * block_ms / 1000), callback=self._callback)
        self._stream.start()
        self.muted = False

    def _callback(self, indata, frames, time_info, status):
        block = indata[:, 0].copy()
        if self.muted:            # ignore our own voice while the avatar speaks
            block[:] = 0
        try:
            self._queue.put_nowait(block)
        except queue.Full:
            pass

    def blocks(self):
        while not self._stop.is_set():
            try:
                yield self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

    def close(self) -> None:
        self._stop.set()
        self._stream.stop()
        self._stream.close()

    def describe(self) -> dict:
        import sounddevice as sd

        info = sd.query_devices(self.device, "input")
        return {"type": "microphone", "name": info["name"], "sample_rate": self.sample_rate}


class ArraySource(AudioSource):
    """Plays back an array in fixed blocks; for WAV files, synthetic audio and tests."""

    def __init__(self, signal: np.ndarray, sample_rate: int = 16000, block_ms: int = 30):
        self.signal = np.asarray(signal, dtype=np.float32)
        self.sample_rate = sample_rate
        self.block = int(sample_rate * block_ms / 1000)

    def blocks(self):
        for i in range(0, len(self.signal), self.block):
            yield self.signal[i:i + self.block]


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Mono float32 samples and sample rate from a 16-bit PCM WAV file."""
    with wave.open(str(path), "rb") as w:
        sr, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError("only 16-bit PCM WAV is supported")
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, sr


def to_wav_bytes(signal: np.ndarray, sample_rate: int) -> bytes:
    import io

    pcm = (np.clip(signal, -1, 1) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def resample(signal: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst:
        return signal
    n = int(round(len(signal) * dst / src))
    return np.interp(np.linspace(0, len(signal) - 1, n), np.arange(len(signal)), signal).astype(np.float32)
