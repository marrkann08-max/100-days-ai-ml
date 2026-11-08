"""The engine protocol: JSON messages over a WebSocket.

Python owns perception, dialogue and storage; a real-time engine owns
rendering. This protocol is the seam between them, so any engine that can open
a WebSocket and load glTF can be the avatar's renderer: the Godot client in
``engine/godot``, or an equivalent in Unity or Unreal.

Each message is a JSON object with a ``type`` field. ``kindred.docsgen`` renders
this module into ``docs/protocol.md``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any, ClassVar

PROTOCOL = "kindred/1"


@dataclass
class Message:
    type: ClassVar[str] = ""
    direction: ClassVar[str] = "server → engine"

    def encode(self) -> str:
        return json.dumps({"type": self.type, **asdict(self)}, separators=(",", ":"))


@dataclass
class Hello(Message):
    """First message after connecting. Lists the morph targets the pose stream will use."""

    type: ClassVar[str] = "hello"
    protocol: str = PROTOCOL
    avatar: str = ""
    blendshapes: list[str] = field(default_factory=list)
    pose_rate_hz: int = 30


@dataclass
class AvatarAsset(Message):
    """The avatar as a base64-encoded binary glTF (.glb). Sent on connect and when it changes."""

    type: ClassVar[str] = "avatar"
    name: str = ""
    glb_base64: str = ""


@dataclass
class PoseFrame(Message):
    """One animation frame: morph-target weights (0..1) and head rotation in degrees."""

    type: ClassVar[str] = "pose"
    t: float = 0.0
    w: dict[str, float] = field(default_factory=dict)
    head: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])   # yaw, pitch, roll
    speaking: bool = False


@dataclass
class Caption(Message):
    """Text to show on screen. Large captions help residents with hearing loss."""

    type: ClassVar[str] = "caption"
    speaker: str = "avatar"
    text: str = ""


@dataclass
class State(Message):
    """Conversation state, so the engine can show a subtle listening or thinking cue."""

    type: ClassVar[str] = "state"
    state: str = "idle"     # idle | listening | thinking | speaking
    mode: str = "companion"


@dataclass
class Ready(Message):
    """Sent by the engine once it has loaded the avatar."""

    type: ClassVar[str] = "ready"
    direction: ClassVar[str] = "engine → server"
    engine: str = ""
    version: str = ""
    morph_targets: int = 0


@dataclass
class EngineEvent(Message):
    """Something happened in the engine, e.g. the resident touched the screen."""

    type: ClassVar[str] = "event"
    direction: ClassVar[str] = "engine → server"
    name: str = ""
    detail: str = ""


MESSAGES: dict[str, type[Message]] = {m.type: m for m in
                                      (Hello, AvatarAsset, PoseFrame, Caption, State, Ready, EngineEvent)}


class ProtocolError(ValueError):
    pass


def decode(raw: str | bytes) -> Message:
    try:
        data: dict[str, Any] = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"not JSON: {exc}") from exc
    kind = data.pop("type", None)
    cls = MESSAGES.get(kind)
    if cls is None:
        raise ProtocolError(f"unknown message type {kind!r}")
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in names})


def pose_message(pose) -> PoseFrame:
    """Compact pose frame: weights rounded and zeros dropped to keep frames small."""
    weights = {k: round(v, 3) for k, v in pose.weights.items() if v >= 0.001}
    return PoseFrame(t=round(pose.t, 3), w=weights, head=[round(a, 2) for a in pose.head], speaking=pose.speaking)
