"""Turn per-utterance features into a session summary."""

from __future__ import annotations

from collections import Counter

import numpy as np

from kindred.domain import FaceFrame, Session, SessionSummary, Speaker, Utterance


def summarise(session: Session, utterances: list[Utterance], faces: list[FaceFrame]) -> SessionSummary:
    resident = [u for u in utterances if u.speaker == Speaker.RESIDENT]
    others = [u for u in utterances if u.speaker != Speaker.RESIDENT]
    start = session.started_at
    end = session.ended_at or (max(u.t_end for u in utterances) if utterances else start)
    summary = SessionSummary(duration_s=max(0.0, (end - start).total_seconds()),
                             resident_turns=len(resident), avatar_turns=len(others))

    def mean(values):
        values = [v for v in values if v is not None]
        return float(np.mean(values)) if values else 0.0

    summary.words = int(sum(u.language.get("words", 0) for u in resident))
    summary.speech_rate_wpm = mean([u.voice.get("speech_rate_wpm") for u in resident if u.voice.get("speech_rate_wpm")])
    summary.pause_ratio = mean([u.voice.get("pause_ratio") for u in resident if "pause_ratio" in u.voice])
    summary.type_token_ratio = mean([u.language.get("type_token_ratio") for u in resident if u.language.get("words")])
    fillers = sum(u.language.get("fillers", 0) for u in resident)
    summary.filler_rate = fillers / summary.words if summary.words else 0.0
    summary.repetitions = sum(1 for u in resident if u.language.get("repeats_turn") is not None)
    summary.mean_valence = mean([u.affect.get("valence") for u in resident if u.affect])
    summary.distress_events = sum(1 for u in resident if u.affect.get("distress") or u.affect.get("help_request"))

    if faces:
        summary.face_presence = float(np.mean([f.present for f in faces]))
        smiles = [(f.blendshapes.get("mouthSmileLeft", 0) + f.blendshapes.get("mouthSmileRight", 0)) / 2
                  for f in faces if f.present]
        summary.mean_smile = float(np.mean(smiles)) if smiles else 0.0

    # A topic "lands" when the resident's reply right after it is positive.
    landed = Counter()
    for prev, cur in zip(utterances, utterances[1:]):
        if cur.speaker == Speaker.RESIDENT and prev.topic and cur.affect.get("valence", 0) > 0.25:
            landed[prev.topic] += 1
    summary.positive_topics = [t for t, _ in landed.most_common(5)]

    for k in ("duration_s", "speech_rate_wpm", "pause_ratio", "type_token_ratio", "filler_rate",
              "mean_valence", "face_presence", "mean_smile"):
        setattr(summary, k, round(getattr(summary, k), 4))
    return summary
