"""A complete, hardware-free run of the system on synthetic data.

It enrols a fictional resident with consent from a substitute decision-maker,
stores the default avatar, then simulates several weekly conversations: a
speech-like synthetic voice, scripted transcripts, synthetic face tracking and
real companion replies (a language model if one is configured, offline otherwise). Every record
is flagged ``synthetic``. Finally it renders an avatar video and writes a
caregiver report.

Run it with ``python -m kindred demo``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

from kindred.avatar.animator import Animator
from kindred.avatar.gltf import export_glb
from kindred.avatar.render import render
from kindred.avatar.rig import FaceRig
from kindred.avatar.speech import TextOnlySpeaker
from kindred.config import OUTPUT, Settings
from kindred.dialogue.backends import choose
from kindred.dialogue.companion import Companion
from kindred.domain import Consent, FaceFrame, LifeStory, Mode, Person, Role, Scope, Speaker
from kindred.perception.asr import ScriptedTranscriber, Transcript, Word
from kindred.pipeline import ConversationPipeline
from kindred.reports import session_report
from kindred.storage.store import MongoStore

SR = 16000

LIFE_STORY = LifeStory(
    preferred_name="Edith",
    hometown="Elora, Ontario",
    occupation="primary school teacher",
    family=["Anna (daughter)", "Tom (grandson)"],
    interests=["gardening", "baking bread"],
    music=["old fiddle tunes"],
    pets=["Biscuit"],
    comforting_phrases=["Anna loves you and visits on Sundays"],
    avoid_topics=["her late husband's illness"],
)


@dataclass
class Line:
    text: str
    mood: str           # smiling | calm | worried
    pace: float = 1.0   # >1 means slower, with more pausing


SCRIPT = [
    Line("Oh hello dear. Is it Sunday today?", "calm"),
    Line("I had a big garden in Elora. Tomatoes and um, the, the thing, the beans.", "smiling", 1.2),
    Line("Anna is my daughter. She is a nurse, you know. She is very kind.", "smiling"),
    Line("Is it Sunday today?", "calm"),
    Line("I want to go home. Where am I?", "worried", 1.1),
    Line("Biscuit was a good dog. He loved the snow.", "smiling"),
    Line("Yes, I used to bake bread every Saturday. The whole house smelled lovely.", "smiling"),
    Line("That's nice. I'm a bit tired now.", "calm", 1.3),
]


# --------------------------------------------------------------------------- synthetic signals
def synthetic_voice(text: str, rng: random.Random, pace: float = 1.0, f0: float = 195.0) -> np.ndarray:
    """Speech-like audio: one voiced, pitch-varying burst per syllable, with pauses.

    Not intelligible, but it has the structure the voice features measure:
    syllable rate, pitch and its variation, and silences between words.
    """
    out = [np.zeros(int(0.15 * SR))]
    for word in text.split():
        syllables = max(1, sum(1 for c in word.lower() if c in "aeiouy"))
        for _ in range(syllables):
            dur = rng.uniform(0.13, 0.2) * pace
            n = int(dur * SR)
            t = np.arange(n) / SR
            pitch = f0 * (1 + 0.08 * rng.uniform(-1, 1)) * (1 + 0.03 * np.sin(2 * np.pi * 3 * t))
            phase = 2 * np.pi * np.cumsum(pitch) / SR
            wave = sum(np.sin(k * phase) / k for k in (1, 2, 3, 4))
            out.append(0.25 * wave * np.sin(np.pi * t / dur) ** 0.6)
        gap = rng.uniform(0.05, 0.12) * pace
        if word.endswith((",", ".", "?")):
            gap += 0.25 * pace
        if word.lower().strip(",.") in ("um", "uh", "the", "thing") and pace > 1.1:
            gap += 1.1      # a word-finding pause
        out.append(np.zeros(int(gap * SR)))
    out.append(np.zeros(int(0.1 * SR)))
    audio = np.concatenate(out).astype(np.float32)
    noise = np.random.default_rng(rng.randint(0, 10 ** 6)).normal(0, 0.002, len(audio))   # room tone
    return (audio + noise).astype(np.float32)


def synthetic_face(mood: str, rng: random.Random) -> dict[str, float]:
    base = {"smiling": (0.55, 0.05, 0.05), "calm": (0.15, 0.05, 0.08), "worried": (0.03, 0.4, 0.45)}[mood]
    smile, frown, brow = (max(0.0, min(1.0, v + rng.gauss(0, 0.05))) for v in base)
    return {"mouthSmileLeft": smile, "mouthSmileRight": smile * rng.uniform(0.9, 1.0),
            "mouthFrownLeft": frown, "mouthFrownRight": frown, "browDownLeft": brow, "browDownRight": brow,
            "eyeBlinkLeft": 0.05, "eyeBlinkRight": 0.05}


def face_stream(pipeline: ConversationPipeline, start: datetime, end: datetime, mood: str, rng: random.Random,
                hz: float = 5.0) -> None:
    t = start
    while t < end:
        present = rng.random() > 0.05
        pipeline.handle_face(FaceFrame(ts=t, session_id=pipeline.session.id, present=present,
                                       blendshapes=synthetic_face(mood, rng) if present else {},
                                       head=(rng.gauss(0, 6), rng.gauss(-3, 4), rng.gauss(0, 2)) if present else (0, 0, 0),
                                       gaze_on_screen=present and rng.random() > 0.15))
        t += timedelta(seconds=1 / hz)


# --------------------------------------------------------------------------- setup
def demo_resident(store: MongoStore) -> Person:
    existing = store.persons.find({"display_name": "Resident A (demo)"}, limit=1)
    if existing:
        return existing[0]
    consent = Consent(granted_by="daughter, attorney for personal care", note="synthetic demo consent",
                      scopes=[Scope.TRANSCRIPTS, Scope.AUDIO, Scope.FACE_FEATURES, Scope.ANALYSIS])
    return store.enroll(Person(role=Role.RESIDENT, display_name="Resident A (demo)", life_story=LIFE_STORY), consent)


def demo_avatar(store: MongoStore, rig: FaceRig):
    existing = store.avatars.find({"name": "companion", "source": "canonical"}, limit=1)
    if existing:
        return existing[0]
    return store.save_avatar("companion", export_glb(rig), rig.blendshape_names, "canonical")


# --------------------------------------------------------------------------- one session
def run_session(store: MongoStore, resident: Person, avatar, started_at: datetime, rng: random.Random,
                settings: Settings, script: list[Line], pace: float = 1.0, backend=None) -> ConversationPipeline:
    backend = backend or choose(settings.llm_backend, settings.llm_url, settings.llm_model, settings.llm_key)
    session = store.start_session(resident, avatar, Mode.COMPANION, devices={"camera": "synthetic", "microphone": "synthetic"},
                                  backend=backend.name, synthetic=True, started_at=started_at)
    pipeline = ConversationPipeline(store, session, Companion(resident, backend), TextOnlySpeaker(), Animator(seed=1),
                                    ScriptedTranscriber())
    greeting = pipeline.greet(at=started_at + timedelta(seconds=2))
    t = greeting.t_end
    for line in script:
        start = t + timedelta(seconds=rng.uniform(1.0, 2.5) * pace)
        audio = synthetic_voice(line.text, rng, line.pace * pace)
        end = start + timedelta(seconds=len(audio) / SR)
        face_stream(pipeline, t, end, line.mood, rng)
        tokens = line.text.split()
        step = (len(audio) / SR) / max(1, len(tokens))
        transcript = Transcript(line.text, [Word(w, i * step, (i + 0.7) * step) for i, w in enumerate(tokens)])
        record = pipeline.handle_speech(audio, start, end, transcript)
        t = record.reply_utterance.t_end if record and record.reply_utterance else end
    pipeline.finish(ended_at=t + timedelta(seconds=3))
    return pipeline


def weekly_variant(rng: random.Random, week: int) -> list[Line]:
    """Earlier weeks: a slightly different subset and order of the same topics."""
    lines = [l for l in SCRIPT if rng.random() > 0.25] or SCRIPT[:3]
    rng.shuffle(lines)
    return [Line(l.text, l.mood if rng.random() > 0.2 else "calm", l.pace) for l in lines]


# --------------------------------------------------------------------------- video
def render_video(pipeline: ConversationPipeline, rig: FaceRig, path: Path, seconds: float = 45.0, fps: int = 20) -> Path:
    """Render the avatar side of the conversation with captions, on a simulated clock."""
    now = [0.0]
    animator = Animator(seed=3, clock=lambda: now[0])
    speaker = TextOnlySpeaker()
    t0 = pipeline.session.started_at
    events = sorted(pipeline.utterances, key=lambda u: u.t_start)
    timeline = [((u.t_start - t0).total_seconds(), u) for u in events]
    width, height = 480, 600
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    caption, cursor = ("", ""), 0
    for i in range(int(seconds * fps)):
        now[0] = i / fps
        while cursor < len(timeline) and timeline[cursor][0] <= now[0]:
            u = timeline[cursor][1]
            if u.speaker == Speaker.AVATAR:
                animator.set_mood(u.affect.get("emotion", "neutral"))
                animator.speak(speaker.say(u.text).track)
            else:
                animator.nod()
            caption = ("Companion" if u.speaker == Speaker.AVATAR else "Edith", u.text)
            cursor += 1
        pose = animator.pose()
        frame = render(rig, pose.weights, pose.head, size=(width, height - 120))
        canvas = np.full((height, width, 3), 250, np.uint8)
        canvas[:height - 120] = frame
        _draw_caption(canvas, caption, top=height - 112)
        writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    writer.release()
    return path


def _draw_caption(img: np.ndarray, caption: tuple[str, str], top: int) -> None:
    who, text = caption
    if not text:
        return
    cv2.putText(img, who, (16, top + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (82, 81, 78), 1, cv2.LINE_AA)
    words, line, y = text.split(), "", top + 46
    for w in words:
        trial = f"{line} {w}".strip()
        if cv2.getTextSize(trial, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 1)[0][0] > img.shape[1] - 32:
            cv2.putText(img, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (11, 11, 11), 1, cv2.LINE_AA)
            line, y = w, y + 26
        else:
            line = trial
    cv2.putText(img, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (11, 11, 11), 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- entry point
def run(settings: Settings, weeks: int = 6, video: bool = True, out_dir: Path = OUTPUT,
        use_llm_notes: bool = False, seed: int = 11) -> dict:
    store = MongoStore(settings)
    store.init()
    rng = random.Random(seed)
    rig = FaceRig.canonical()
    resident = demo_resident(store)
    avatar = demo_avatar(store, rig)
    backend = choose(settings.llm_backend, settings.llm_url, settings.llm_model, settings.llm_key)
    today = datetime.now(timezone.utc).replace(hour=14, minute=0, second=0, microsecond=0)

    # Earlier weeks: speech slows a little and pauses grow, so the trend charts have something to show.
    for w in range(weeks - 1, 0, -1):
        pace = 1.0 + 0.04 * (weeks - 1 - w)
        run_session(store, resident, avatar, today - timedelta(weeks=w), rng, settings,
                    weekly_variant(rng, w), pace=pace, backend=backend)
    latest = run_session(store, resident, avatar, today, rng, settings, SCRIPT,
                         pace=1.0 + 0.04 * (weeks - 1), backend=backend)

    out_dir.mkdir(parents=True, exist_ok=True)
    report = session_report(store, latest.session.id, out_dir, use_llm=use_llm_notes)
    (out_dir / "companion.glb").write_bytes(export_glb(rig))
    result = {"session_id": str(latest.session.id), "report": str(report), "backend": backend.name,
              "glb": str(out_dir / "companion.glb")}
    if video:
        result["video"] = str(render_video(latest, rig, out_dir / "demo-session.mp4"))
    return result
