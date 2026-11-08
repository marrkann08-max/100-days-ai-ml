"""Domain objects shared by every layer.

Each record is a dataclass that knows how to turn itself into a MongoDB document
(`to_doc`) and back (`from_doc`). Storage classes only ever see these objects, so
the rest of the code never handles raw dictionaries.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, ClassVar, TypeVar

from bson import ObjectId

T = TypeVar("T", bound="Record")


def utcnow() -> datetime:
    # MongoDB stores milliseconds; truncating keeps round-trips equal in tests.
    now = datetime.now(timezone.utc)
    return now.replace(microsecond=now.microsecond // 1000 * 1000)


class Role(str, Enum):
    RESIDENT = "resident"      # the person living with dementia
    FAMILY = "family"          # a relative whose likeness may be used for an avatar
    CAREGIVER = "caregiver"    # staff who read reports and receive alerts


class Scope(str, Enum):
    """What a consent record permits. Storage checks these before every write."""

    TRANSCRIPTS = "transcripts"
    AUDIO = "audio"
    VIDEO = "video"
    FACE_FEATURES = "face_features"
    ANALYSIS = "analysis"
    LIKENESS = "likeness"      # a family member allows their face to become an avatar


class Speaker(str, Enum):
    RESIDENT = "resident"
    AVATAR = "avatar"
    OPERATOR = "operator"      # a family member speaking live through the avatar


class Mode(str, Enum):
    COMPANION = "companion"    # the AI speaks through the avatar
    PUPPET = "puppet"          # a live person drives the avatar's face and voice


@dataclass
class Record:
    """Base class: dataclass <-> MongoDB document conversion."""

    collection: ClassVar[str] = ""
    id: ObjectId | None = None

    def to_doc(self) -> dict[str, Any]:
        doc = {}
        for f in fields(self):
            if f.name == "id":
                continue
            doc[f.name] = encode(getattr(self, f.name))
        if self.id is not None:
            doc["_id"] = self.id
        return doc

    @classmethod
    def from_doc(cls: type[T], doc: dict[str, Any]) -> T:
        names = {f.name for f in fields(cls)}
        values = {k: v for k, v in doc.items() if k in names}
        values["id"] = doc.get("_id")
        obj = cls(**values)
        obj._decode()
        return obj

    def _decode(self) -> None:
        """Hook for subclasses to rebuild nested objects and enums."""
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, datetime) and value.tzinfo is None:
                setattr(self, f.name, value.replace(tzinfo=timezone.utc))


def encode(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (set, frozenset)):
        return sorted(encode(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    if hasattr(value, "__dataclass_fields__"):
        return encode(asdict(value))
    return value


@dataclass
class LifeStory:
    """Long-term memories the companion can draw on (reminiscence).

    Filled in with the family and care team. Long-term memories are usually the
    best preserved, so these topics tend to be the most comfortable to talk about.
    """

    preferred_name: str = ""
    hometown: str = ""
    occupation: str = ""
    family: list[str] = field(default_factory=list)       # "Anna (daughter)"
    interests: list[str] = field(default_factory=list)    # "gardening", "hockey"
    music: list[str] = field(default_factory=list)
    pets: list[str] = field(default_factory=list)
    comforting_phrases: list[str] = field(default_factory=list)
    avoid_topics: list[str] = field(default_factory=list)  # e.g. a late spouse, if upsetting

    @classmethod
    def from_dict(cls, data: dict | None) -> "LifeStory":
        data = data or {}
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class Person(Record):
    collection: ClassVar[str] = "persons"
    role: Role = Role.RESIDENT
    display_name: str = ""          # pseudonym used in reports and logs
    life_story: LifeStory = field(default_factory=LifeStory)
    created_at: datetime = field(default_factory=utcnow)

    def _decode(self) -> None:
        super()._decode()
        self.role = Role(self.role)
        if isinstance(self.life_story, dict):
            self.life_story = LifeStory.from_dict(self.life_story)


@dataclass
class Consent(Record):
    """A consent decision, recorded and never edited; withdrawing adds a timestamp."""

    collection: ClassVar[str] = "consents"
    person_id: ObjectId | None = None
    granted_by: str = ""            # "self" or the substitute decision-maker's role
    scopes: list[Scope] = field(default_factory=list)
    granted_at: datetime = field(default_factory=utcnow)
    expires_at: datetime | None = None
    withdrawn_at: datetime | None = None
    note: str = ""

    def _decode(self) -> None:
        super()._decode()
        self.scopes = [Scope(s) for s in self.scopes]

    def active(self, at: datetime | None = None) -> bool:
        at = at or utcnow()
        if self.withdrawn_at is not None and self.withdrawn_at <= at:
            return False
        return self.expires_at is None or self.expires_at > at

    def allows(self, scope: Scope, at: datetime | None = None) -> bool:
        return self.active(at) and scope in self.scopes


@dataclass
class Avatar(Record):
    collection: ClassVar[str] = "avatars"
    name: str = ""
    source: str = "canonical"       # canonical | photo
    person_id: ObjectId | None = None
    glb_file_id: ObjectId | None = None
    blendshapes: list[str] = field(default_factory=list)
    photo_file_id: ObjectId | None = None       # source photo, so the rig can be rebuilt
    landmarks: list[list[float]] | None = None  # the photo's 468 normalised landmarks
    created_at: datetime = field(default_factory=utcnow)


@dataclass
class SessionSummary:
    """Per-session aggregates, embedded in the session document after analysis."""

    duration_s: float = 0.0
    resident_turns: int = 0
    avatar_turns: int = 0
    words: int = 0
    speech_rate_wpm: float = 0.0
    pause_ratio: float = 0.0
    type_token_ratio: float = 0.0
    filler_rate: float = 0.0
    repetitions: int = 0
    mean_valence: float = 0.0
    face_presence: float = 0.0
    mean_smile: float = 0.0
    distress_events: int = 0
    positive_topics: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict | None) -> "SessionSummary":
        data = data or {}
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class Session(Record):
    collection: ClassVar[str] = "sessions"
    resident_id: ObjectId | None = None
    avatar_id: ObjectId | None = None
    mode: Mode = Mode.COMPANION
    started_at: datetime = field(default_factory=utcnow)
    ended_at: datetime | None = None
    consent_scopes: list[Scope] = field(default_factory=list)
    devices: dict = field(default_factory=dict)
    backend: str = ""
    synthetic: bool = False          # demo data is always flagged
    summary: SessionSummary | None = None

    def _decode(self) -> None:
        super()._decode()
        self.mode = Mode(self.mode)
        self.consent_scopes = [Scope(s) for s in self.consent_scopes]
        if isinstance(self.summary, dict):
            self.summary = SessionSummary.from_dict(self.summary)

    def allows(self, scope: Scope) -> bool:
        return scope in self.consent_scopes


@dataclass
class Utterance(Record):
    """One turn of speech. ``text`` is plaintext in memory and encrypted at rest."""

    collection: ClassVar[str] = "utterances"
    session_id: ObjectId | None = None
    speaker: Speaker = Speaker.RESIDENT
    t_start: datetime = field(default_factory=utcnow)
    t_end: datetime = field(default_factory=utcnow)
    text: str = ""
    voice: dict = field(default_factory=dict)      # pitch, loudness, rate, pauses
    language: dict = field(default_factory=dict)   # fillers, vague words, repetition
    affect: dict = field(default_factory=dict)     # valence, distress, smile
    topic: str = ""
    audio_file_id: ObjectId | None = None
    expires_at: datetime | None = None

    def _decode(self) -> None:
        super()._decode()
        self.speaker = Speaker(self.speaker)

    @property
    def duration_s(self) -> float:
        return max(0.0, (self.t_end - self.t_start).total_seconds())


@dataclass
class FaceFrame:
    """One sample of facial features. Stored in a MongoDB time-series collection."""

    ts: datetime
    session_id: ObjectId
    present: bool
    blendshapes: dict[str, float] = field(default_factory=dict)
    head: tuple[float, float, float] = (0.0, 0.0, 0.0)   # yaw, pitch, roll in degrees
    gaze_on_screen: bool = False

    def to_doc(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "meta": {"session_id": self.session_id},
            "present": self.present,
            "bs": {k: round(float(v), 4) for k, v in self.blendshapes.items()},
            "head": [round(float(a), 2) for a in self.head],
            "gaze": self.gaze_on_screen,
        }

    @classmethod
    def from_doc(cls, doc: dict[str, Any]) -> "FaceFrame":
        ts = doc["ts"]
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return cls(ts=ts, session_id=doc["meta"]["session_id"], present=doc["present"],
                   blendshapes=doc.get("bs", {}), head=tuple(doc.get("head", (0, 0, 0))),
                   gaze_on_screen=doc.get("gaze", False))


@dataclass
class Alert(Record):
    collection: ClassVar[str] = "alerts"
    session_id: ObjectId | None = None
    kind: str = "distress"          # distress | help_request | no_response
    message: str = ""
    ts: datetime = field(default_factory=utcnow)
    acknowledged: bool = False


def expiry(days: int, start: datetime | None = None) -> datetime:
    return (start or utcnow()) + timedelta(days=days)
