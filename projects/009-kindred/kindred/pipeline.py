"""The conversation pipeline: one place where perception, dialogue, the avatar
and storage meet.

Live sessions (`kindred.app`) and the scripted demo (`kindred.demo`) both drive
this class; only the sources of audio, video and time differ. Every timestamp
is passed in explicitly, which is what lets the demo simulate weeks of
sessions in seconds.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from kindred.analysis import affect as affect_mod
from kindred.analysis import language as language_mod
from kindred.analysis.session import summarise
from kindred.avatar.animator import Animator
from kindred.avatar.speech import Speaker, play
from kindred.capture.sources import to_wav_bytes
from kindred.dialogue.companion import Companion, CompanionTurn
from kindred.domain import FaceFrame, Scope, Session, SessionSummary, Speaker as Who, Utterance, utcnow
from kindred.perception import voice as voice_mod
from kindred.perception.asr import Transcriber, Transcript
from kindred.storage.store import MongoStore

log = logging.getLogger(__name__)


@dataclass
class TurnRecord:
    """What happened in one resident turn, returned for display and tests."""

    resident: Utterance
    reply: CompanionTurn | None
    reply_utterance: Utterance | None
    alert_kind: str | None


class ConversationPipeline:
    def __init__(self, store: MongoStore, session: Session, companion: Companion | None,
                 speaker: Speaker, animator: Animator, transcriber: Transcriber,
                 bridge=None, play_audio: bool = False, sample_rate: int = 16000):
        self.store = store
        self.session = session
        self.companion = companion
        self.speaker = speaker
        self.animator = animator
        self.transcriber = transcriber
        self.bridge = bridge
        self.play_audio = play_audio
        self.sample_rate = sample_rate
        self.utterances: list[Utterance] = []
        self._faces: list[FaceFrame] = []
        self._face_buffer: list[FaceFrame] = []
        self._lock = threading.Lock()
        self.last_topic = ""
        self.speaking_until: datetime | None = None

    # ------------------------------------------------------------------ face
    def handle_face(self, frame: FaceFrame) -> None:
        with self._lock:
            self._faces.append(frame)
            self._face_buffer.append(frame)
            if len(self._face_buffer) >= 60:
                self._flush_faces()

    def _flush_faces(self) -> None:
        if self._face_buffer:
            self.store.faces.add_many(self.session, self._face_buffer)
            self._face_buffer = []

    def face_during(self, start: datetime, end: datetime) -> tuple[dict[str, float] | None, float]:
        """Mean blendshapes while the resident spoke, and the share of frames with a face."""
        with self._lock:
            window = [f for f in self._faces if start <= f.ts <= end]
        if not window:
            return None, 0.0
        present = [f for f in window if f.present]
        if not present:
            return None, 0.0
        keys = set().union(*(f.blendshapes for f in present))
        mean = {k: float(np.mean([f.blendshapes.get(k, 0.0) for f in present])) for k in keys}
        return mean, len(present) / len(window)

    @staticmethod
    def face_note(face: dict[str, float] | None, presence: float) -> str:
        if face is None or presence < 0.3:
            return "face: not clearly visible"
        smile = (face.get("mouthSmileLeft", 0) + face.get("mouthSmileRight", 0)) / 2
        worry = (face.get("browDownLeft", 0) + face.get("browDownRight", 0) + face.get("mouthFrownLeft", 0)
                 + face.get("mouthFrownRight", 0)) / 4
        if smile > 0.35:
            return "face: smiling"
        if worry > 0.3:
            return "face: looks worried or frowning"
        return "face: calm"

    # ------------------------------------------------------------------ speech
    def handle_speech(self, audio: np.ndarray, start: datetime, end: datetime,
                      transcript: Transcript | None = None) -> TurnRecord | None:
        """A resident turn from audio (transcribed here unless a transcript is given)."""
        transcript = transcript or self.transcriber.transcribe(audio, self.sample_rate)
        if not transcript.text.strip():
            return None
        voice = voice_mod.analyse(audio, self.sample_rate)
        voice.speech_rate_wpm = transcript.speech_rate_wpm(voice.duration_s)
        audio_id = self.store.media.put(to_wav_bytes(audio, self.sample_rate), f"{start:%Y%m%dT%H%M%S}.wav",
                                        "audio", "audio/wav", self.session)
        return self._resident_turn(transcript.text, start, end, voice.to_dict(), audio_id)

    def handle_text(self, text: str, start: datetime, end: datetime | None = None) -> TurnRecord | None:
        """A typed resident turn (keyboard mode): no audio, so no voice features."""
        if not text.strip():
            return None
        return self._resident_turn(text, start, end or start + timedelta(seconds=max(1.0, len(text.split()) / 2.2)),
                                   {}, None)

    def _resident_turn(self, text: str, start: datetime, end: datetime, voice: dict, audio_id) -> TurnRecord:
        earlier = [u.text for u in self.utterances if u.speaker == Who.RESIDENT]
        language = language_mod.analyse(text, earlier)
        face, presence = self.face_during(start, end)
        reading = affect_mod.read(text, face)
        utterance = Utterance(speaker=Who.RESIDENT, t_start=start, t_end=end, text=text, voice=voice,
                              language=language.to_dict(), affect=reading.to_dict(), topic=self.last_topic,
                              audio_file_id=audio_id)
        self.store.utterances.add(self.session, utterance)
        self.utterances.append(utterance)
        if self.bridge:
            self.bridge.caption("resident", text)
        self.animator.nod()

        reply, reply_utt, alert_kind = None, None, None
        if self.companion is not None:
            if self.bridge:
                self.bridge.state("thinking")
            reply = self.companion.respond(text, reading, language, self.face_note(face, presence), now=start)
            if reply.alert:
                alert_kind, message = reply.alert
                self.store.alerts.raise_alert(self.session, alert_kind, message, ts=end)
                log.warning("caregiver alert: %s", message)
            reply_utt = self.say(reply, at=end + timedelta(seconds=0.8))
        return TurnRecord(utterance, reply, reply_utt, alert_kind)

    # ------------------------------------------------------------------ avatar output
    def greet(self, at: datetime | None = None) -> Utterance | None:
        if self.companion is None:
            return None
        return self.say(self.companion.greet(), at=at or utcnow())

    def nudge(self, at: datetime | None = None) -> Utterance | None:
        if self.companion is None:
            return None
        return self.say(self.companion.nudge(), at=at or utcnow())

    def say(self, turn: CompanionTurn, at: datetime) -> Utterance:
        spoken = self.speaker.say(turn.text)
        self.animator.set_mood(turn.emotion)
        self.animator.speak(spoken.track)
        if self.bridge:
            self.bridge.caption("avatar", turn.text)
            self.bridge.state("speaking")
        if self.play_audio and spoken.audio is not None:
            play(spoken.audio, spoken.sample_rate)
        self.last_topic = turn.topic
        end = at + timedelta(seconds=spoken.duration_s)
        self.speaking_until = end
        utterance = Utterance(speaker=Who.AVATAR, t_start=at, t_end=end, text=turn.text, topic=turn.topic,
                              affect={"emotion": turn.emotion, "backend": turn.backend})
        self.store.utterances.add(self.session, utterance)
        self.utterances.append(utterance)
        return utterance

    # ------------------------------------------------------------------ end
    def finish(self, ended_at: datetime | None = None) -> SessionSummary:
        with self._lock:
            self._flush_faces()
            faces = list(self._faces) if self.session.allows(Scope.FACE_FEATURES) else []
        self.session.ended_at = ended_at or utcnow()
        utterances = self.store.utterances.for_session(self.session.id)
        summary = summarise(self.session, utterances, faces)
        if not self.session.allows(Scope.ANALYSIS):
            summary = SessionSummary(duration_s=summary.duration_s, resident_turns=summary.resident_turns,
                                     avatar_turns=summary.avatar_turns)
        self.store.sessions.finish(self.session, summary)
        return summary
