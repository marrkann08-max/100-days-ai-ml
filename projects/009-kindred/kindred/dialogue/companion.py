"""The companion: perception in, a safe spoken reply and any caregiver alert out."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from kindred.analysis.affect import AffectReading
from kindred.analysis.language import LanguageFeatures
from kindred.dialogue import policy
from kindred.dialogue.backends import ConversationBackend, ModelReply, Turn
from kindred.domain import Person


TIME_WORDS = re.compile(r"\b(today|tomorrow|day|date|time|morning|afternoon|evening|night|week|month|year|"
                        r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I)


def part_of_day(hour: int) -> str:
    return "morning" if hour < 12 else "afternoon" if hour < 17 else "evening" if hour < 21 else "night"


def clock_note(now: datetime) -> str:
    local = now.astimezone()
    return f"clock: it is {local:%A} {part_of_day(local.hour)}, {local.day} {local:%B %Y}"


@dataclass
class CompanionTurn:
    text: str
    topic: str
    emotion: str
    backend: str
    alert: tuple[str, str] | None = None     # (kind, message) for caregivers


class Companion:
    def __init__(self, resident: Person, backend: ConversationBackend, name: str = "Sam"):
        self.resident = resident
        self.backend = backend
        self.name = name
        self.system = policy.system_prompt(resident, name)
        self.history: list[Turn] = []

    def _finish(self, reply: ModelReply, alert: tuple[str, str] | None) -> CompanionTurn:
        text = policy.apply(reply.reply)
        self.history.append(Turn("companion", text))
        if alert is None and reply.needs_caregiver:
            alert = ("distress", reply.caregiver_note or "The conversation model asked for a staff check-in.")
        return CompanionTurn(text, reply.topic, reply.emotion, reply.backend or self.backend.name, alert)

    def greet(self) -> CompanionTurn:
        return self._finish(self.backend.respond(self.system, self.history, self.resident), None)

    def respond(self, text: str, affect: AffectReading | None = None,
                language: LanguageFeatures | None = None, face_note: str = "",
                now: datetime | None = None) -> CompanionTurn:
        notes = []
        if face_note:
            notes.append(face_note)
        if now is not None and TIME_WORDS.search(text):
            # Gentle orientation: answer questions about the day truthfully.
            notes.append(clock_note(now))
        if language is not None and language.repeats_turn is not None:
            notes.append("repeated: this repeats something they said earlier; answer as if for the first time")
        if language is not None and "word-finding (vague words)" in language.cues:
            notes.append("they seem to be searching for words; be patient and offer a gentle guess")
        alert = None
        if affect is not None:
            if affect.help_request:
                notes.append("help request: they are asking for help")
                alert = ("help_request", "Resident asked for help or mentioned pain or a fall.")
            elif affect.distress:
                notes.append("distress: they sound distressed or disoriented")
                alert = ("distress", "Resident seemed distressed or disoriented.")
        self.history.append(Turn("resident", text, notes))
        return self._finish(self.backend.respond(self.system, self.history, self.resident), alert)

    def nudge(self) -> CompanionTurn:
        """After a long silence: a gentle, low-pressure prompt."""
        self.history.append(Turn("resident", "", ["silence: they have been quiet for a while"]))
        return self._finish(self.backend.respond(self.system, self.history, self.resident), None)
