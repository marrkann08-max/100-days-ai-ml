"""Face tracking with MediaPipe Face Landmarker.

One model gives everything the system needs from a camera frame:

- 478 3D landmarks, used to reconstruct a person's face as an avatar;
- 52 ARKit-named blendshape scores, used to analyse expression and to drive
  the avatar's face live (puppeteering);
- a facial transformation matrix, from which head yaw, pitch and roll follow.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np

from kindred.avatar.topology import BLENDSHAPES
from kindred.domain import FaceFrame
from kindred.models import FACE_LANDMARKER, ensure

# Expression channels kept for analysis (a subset of MediaPipe's 52).
ANALYSIS_CHANNELS = ("mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
                     "browDownLeft", "browDownRight", "browInnerUp", "eyeBlinkLeft", "eyeBlinkRight",
                     "jawOpen", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookDownLeft")


@dataclass
class FaceObservation:
    present: bool
    blendshapes: dict[str, float] = field(default_factory=dict)
    head: tuple[float, float, float] = (0.0, 0.0, 0.0)   # yaw, pitch, roll (degrees)
    landmarks: np.ndarray | None = None                  # (478, 3) normalised image coordinates

    @property
    def gaze_on_screen(self) -> bool:
        """Rough attention estimate: face turned toward the camera within ~20 degrees."""
        yaw, pitch, _ = self.head
        return self.present and abs(yaw) < 20 and abs(pitch) < 20

    def rig_weights(self) -> dict[str, float]:
        """The blendshapes the avatar rig understands, for puppeteering."""
        return {k: self.blendshapes.get(k, 0.0) for k in BLENDSHAPES}

    def to_frame(self, ts: datetime, session_id) -> FaceFrame:
        return FaceFrame(ts=ts, session_id=session_id, present=self.present,
                         blendshapes={k: self.blendshapes[k] for k in ANALYSIS_CHANNELS if k in self.blendshapes},
                         head=self.head, gaze_on_screen=self.gaze_on_screen)


def head_angles(matrix: np.ndarray) -> tuple[float, float, float]:
    """Yaw, pitch, roll in degrees from MediaPipe's 4x4 facial transformation matrix."""
    r = np.asarray(matrix)[:3, :3]
    sy = math.hypot(r[0, 0], r[1, 0])
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    yaw = math.degrees(math.atan2(-r[2, 0], sy))
    roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return yaw, pitch, roll


class FaceAnalyzer:
    """Wraps the MediaPipe Face Landmarker for video streams or single images."""

    def __init__(self, video: bool = True):
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure(FACE_LANDMARKER))),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._video = video
        self._last_ms = -1

    def analyze(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None) -> FaceObservation:
        import mediapipe as mp

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self._video:
            ts = int(timestamp_ms if timestamp_ms is not None else self._last_ms + 33)
            ts = max(ts, self._last_ms + 1)          # MediaPipe needs increasing timestamps
            self._last_ms = ts
            result = self._landmarker.detect_for_video(image, ts)
        else:
            result = self._landmarker.detect(image)
        if not result.face_landmarks:
            return FaceObservation(present=False)
        landmarks = np.array([[p.x, p.y, p.z] for p in result.face_landmarks[0]], dtype=np.float32)
        scores = {c.category_name: float(c.score) for c in result.face_blendshapes[0]}
        matrices = result.facial_transformation_matrixes
        head = head_angles(matrices[0]) if matrices else (0.0, 0.0, 0.0)
        return FaceObservation(True, scores, head, landmarks)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
