"""Runtime settings, read from environment variables with sensible defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
MODELS = ROOT / "models"
OUTPUT = ROOT / "output"


@dataclass(frozen=True)
class Settings:
    """All tunable settings in one place.

    Every field can be overridden by an environment variable named
    ``KINDRED_<FIELD_NAME_UPPERCASE>``; for example ``KINDRED_MONGO_URI``.
    """

    mongo_uri: str = "mongodb://localhost:27017"
    database: str = "kindred"
    # Fernet key (urlsafe base64) for encrypting transcripts at rest. If empty,
    # a key file is created next to the project on first use.
    field_key: str = ""
    key_file: str = str(ROOT / ".kindred.key")

    # Retention: derived face features and raw media expire automatically.
    face_retention_days: int = 180
    media_retention_days: int = 90
    transcript_retention_days: int = 365

    # Conversation model: any chat-completions HTTP endpoint (hosted or local).
    # The offline backend is used when no endpoint is configured.
    llm_backend: str = "auto"  # auto | llm | offline
    llm_url: str = ""          # e.g. http://localhost:8080/v1/chat/completions
    llm_model: str = ""
    llm_key: str = ""

    # Speech recognition.
    asr_model: str = "base.en"
    asr_device: str = "cpu"

    # Audio capture.
    sample_rate: int = 16000
    vad_threshold_db: float = -42.0
    vad_hangover_ms: int = 700
    vad_min_speech_ms: int = 300

    # Engine bridge.
    bridge_host: str = "127.0.0.1"
    bridge_port: int = 8765
    pose_rate_hz: int = 30

    # Turn-taking: how long the resident can be silent before a gentle prompt.
    silence_prompt_s: float = 25.0

    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        values = {}
        for f in fields(cls):
            if f.name == "extra":
                continue
            raw = os.environ.get(f"KINDRED_{f.name.upper()}")
            if raw is None:
                continue
            kind = type(f.default)
            values[f.name] = kind(raw) if kind in (int, float) else raw
        values.update(overrides)
        return cls(**values)
