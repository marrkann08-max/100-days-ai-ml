"""Conversation backends: a language model over HTTP, and an offline fallback.

Both return the same structured `ModelReply`, so the companion never cares
which one answered. If the API is unreachable or declines, the companion falls
back to the offline backend for that turn: a resident should never be left
waiting in silence.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from kindred.analysis.language import content_words
from kindred.domain import Person

log = logging.getLogger(__name__)

EMOTIONS = ["content", "happy", "sad", "anxious", "confused", "angry", "tired", "neutral"]

REPLY_SCHEMA = {
    "type": "object",
    "properties": {
        "reply": {"type": "string", "description": "What the companion says aloud."},
        "emotion": {"type": "string", "enum": EMOTIONS,
                    "description": "Best guess at how the resident feels right now."},
        "topic": {"type": "string", "description": "One- or two-word topic of the reply, e.g. 'gardening'."},
        "needs_caregiver": {"type": "boolean",
                            "description": "True if staff should check in (help request, pain, fall, strong distress)."},
        "caregiver_note": {"type": "string", "description": "Short note for staff, or empty."},
    },
    "required": ["reply", "emotion", "topic", "needs_caregiver", "caregiver_note"],
    "additionalProperties": False,
}


@dataclass
class Turn:
    speaker: str        # "resident" | "companion"
    text: str
    notes: list[str] = field(default_factory=list)   # perception notes for the model


@dataclass
class ModelReply:
    reply: str
    emotion: str = "neutral"
    topic: str = ""
    needs_caregiver: bool = False
    caregiver_note: str = ""
    backend: str = ""


class ConversationBackend(ABC):
    name = "abstract"

    @abstractmethod
    def respond(self, system: str, history: list[Turn], person: Person) -> ModelReply:
        """Produce the companion's next turn from the conversation so far."""


# ---------------------------------------------------------------------------- Hosted LLM
def llm_endpoint_configured() -> bool:
    return bool(os.environ.get("KINDRED_LLM_URL"))


def http_post_json(url: str, payload: dict, key: str = "", timeout: float = 30.0) -> dict:
    """POST JSON and return the decoded reply. Raises OSError on network or HTTP failure."""
    import urllib.request

    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


class LLMBackend(ConversationBackend):
    """Any hosted or local language model behind a standard chat-completions HTTP endpoint.

    Configure with KINDRED_LLM_URL (the endpoint), KINDRED_LLM_MODEL and, if the
    server needs one, KINDRED_LLM_KEY. Replies are requested as JSON matching
    REPLY_SCHEMA. Network errors, refusals and malformed replies all fall back to
    the offline backend for that turn.
    """

    def __init__(self, url: str = "", model: str = "", key: str = "", post=None):
        self.url = url or os.environ.get("KINDRED_LLM_URL", "")
        self.model = model or os.environ.get("KINDRED_LLM_MODEL", "")
        self.key = key or os.environ.get("KINDRED_LLM_KEY", "")
        self.post = post or (lambda payload: http_post_json(self.url, payload, self.key))
        self.name = self.model or "llm"
        self.offline = OfflineBackend()

    def build_request(self, system: str, history: list[Turn]) -> dict:
        messages = []
        for turn in history:
            role = "user" if turn.speaker == "resident" else "assistant"
            text = turn.text
            if role == "user" and turn.notes:
                text = "".join(f"[{n}] " for n in turn.notes) + text
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"] += "\n" + text
            else:
                messages.append({"role": role, "content": text})
        if not messages or messages[0]["role"] != "user":
            messages.insert(0, {"role": "user", "content": "[The resident has just sat down in front of the screen.]"})
        if messages[-1]["role"] != "user":
            messages.append({"role": "user", "content": "[The resident is quiet.]"})
        return {
            "model": self.model,
            "max_tokens": 600,      # replies are one or two sentences
            "messages": [{"role": "system", "content": system}] + messages,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "companion_reply", "schema": REPLY_SCHEMA, "strict": True}},
        }

    def respond(self, system: str, history: list[Turn], person: Person) -> ModelReply:
        request = self.build_request(system, history)
        try:
            response = self.post(request)
        except (OSError, ValueError) as exc:
            log.warning("language model unavailable (%s); using the offline reply for this turn", type(exc).__name__)
            return self._offline(system, history, person, "api-error")
        try:
            choice = response["choices"][0]
        except (KeyError, IndexError, TypeError):
            return self._offline(system, history, person, "bad-json")
        if choice.get("finish_reason") == "content_filter" or choice.get("message", {}).get("refusal"):
            return self._offline(system, history, person, "refusal")
        try:
            data = json.loads(choice["message"]["content"])
            reply = data["reply"]
        except (KeyError, TypeError, json.JSONDecodeError):
            log.warning("unparseable reply; using the offline reply for this turn")
            return self._offline(system, history, person, "bad-json")
        return ModelReply(reply=reply, emotion=data.get("emotion", "neutral"),
                          topic=data.get("topic", ""), needs_caregiver=bool(data.get("needs_caregiver")),
                          caregiver_note=data.get("caregiver_note", ""), backend=response.get("model", self.name))

    def _offline(self, system, history, person, reason: str) -> ModelReply:
        reply = self.offline.respond(system, history, person)
        reply.backend = f"offline ({reason})"
        return reply


# ------------------------------------------------------------------------------ Offline
class OfflineBackend(ConversationBackend):
    """Rule-based, reminiscence-focused replies built from the life story.

    Less fluent than a language model, but predictable, private and free, and
    it follows the same policy. Used when no API credentials are configured,
    and as the per-turn fallback when the API fails.
    """

    name = "offline"

    def __init__(self, seed: int = 7):
        self.rng = random.Random(seed)
        self.used: list[str] = []

    def _prompts(self, person: Person) -> list[tuple[str, str]]:
        s = person.life_story
        out = []
        if s.hometown:
            out.append(("hometown", f"You grew up in {s.hometown}, didn't you? Was it a busy place or a quiet one?"))
        if s.occupation:
            out.append(("work", f"I heard you worked as {_article(s.occupation)}. Did you enjoy it?"))
        for member in s.family:
            name = member.split(" (")[0]
            out.append((f"family:{name}", f"Tell me about {name}. What is {name} like?"))
        for interest in s.interests:
            out.append((interest, f"I hear you love {interest}. What do you like most about it?"))
        for song in s.music:
            out.append(("music", f"Do you like {song}? We could listen to some together."))
        for pet in s.pets:
            out.append(("pets", f"Tell me about {pet}. Was {pet} a good companion?"))
        out.append(("weather", "It's nice to sit and chat. Do you like sunny days or rainy days best?"))
        return out

    def _next_prompt(self, person: Person) -> tuple[str, str]:
        options = [p for p in self._prompts(person) if p[0] not in self.used[-4:]]
        topic, line = options[0] if options else self.rng.choice(self._prompts(person))
        self.used.append(topic)
        return topic, line

    def respond(self, system: str, history: list[Turn], person: Person) -> ModelReply:
        name = person.life_story.preferred_name or person.display_name
        resident_turns = [t for t in history if t.speaker == "resident"]
        if not resident_turns:
            topic, prompt = self._next_prompt(person)
            return ModelReply(f"Hello {name}, it's lovely to see you. {prompt}", "neutral", topic, backend=self.name)
        last = resident_turns[-1]
        text = last.text.lower()
        notes = " ".join(last.notes).lower()

        if "help request" in notes:
            return ModelReply(f"I'm asking someone to come and help you right now, {name}. I'm right here with you.",
                              "anxious", "help", True, "Resident asked for help.", self.name)
        if "distress" in notes:
            comfort = (person.life_story.comforting_phrases or ["You're safe here, and people here care about you"])[0]
            topic, prompt = self._next_prompt(person)
            return ModelReply(f"That sounds hard, {name}. {comfort}. {prompt}", "anxious", topic, False,
                              "Resident seemed distressed.", self.name)
        clock = next((n for n in last.notes if n.startswith("clock: it is ")), "")
        if clock and text.rstrip().endswith("?"):
            day, rest = clock[len("clock: it is "):].split(" ", 1)
            when = rest.split(",")[0]
            topic, prompt = self._next_prompt(person)
            return ModelReply(f"Today is {day}, {name}, and it's a nice {when}. {prompt}", "content", topic,
                              backend=self.name)
        if not text.strip():
            topic, prompt = self._next_prompt(person)
            return ModelReply(f"I'm still here, {name}. {prompt}", "neutral", topic, backend=self.name)

        words = content_words(text)
        s = person.life_story
        for member in s.family:
            first = member.split(" (")[0]
            if first.lower() in words:
                return ModelReply(f"{first} sounds wonderful. What do you like doing together with {first}?",
                                  "content", f"family:{first}", backend=self.name)
        for interest in s.interests:
            if content_words(interest) & words:
                return ModelReply(f"Oh, {interest}! That sounds lovely. What was your favourite part?",
                                  "happy", interest, backend=self.name)
        if s.hometown and s.hometown.lower().split(",")[0] in text:
            return ModelReply(f"{s.hometown} sounds like a special place. What did you like to do there?",
                              "content", "hometown", backend=self.name)
        if "repeated" in notes or text.rstrip().endswith("?"):
            topic, prompt = self._next_prompt(person)
            return ModelReply(f"That's a good question, {name}. I'll ask the staff for you. {prompt}",
                              "neutral", topic, backend=self.name)
        if any(w in words for w in ("sad", "lonely", "tired", "miss", "upset", "worried")):
            return ModelReply(f"I'm sorry you feel that way, {name}. I'm here with you. Would a cup of tea help?",
                              "sad", "comfort", backend=self.name)
        topic, prompt = self._next_prompt(person)
        return ModelReply(f"That's lovely, {name}. {prompt}", "content", topic, backend=self.name)


def _article(noun: str) -> str:
    return ("an " if re.match(r"[aeiou]", noun.lower()) else "a ") + noun


def choose(kind: str = "auto", url: str = "", model: str = "", key: str = "") -> ConversationBackend:
    if kind == "offline" or (kind == "auto" and not (url or llm_endpoint_configured())):
        return OfflineBackend()
    return LLMBackend(url=url, model=model, key=key)
