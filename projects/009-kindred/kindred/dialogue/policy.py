"""Dementia-aware conversation policy.

The guidelines follow widely published advice on communicating with people
living with dementia (for example from Alzheimer societies): short sentences,
one question at a time, offer simple choices, never correct or quiz memory,
respond to the feeling behind the words, and redirect gently when someone is
distressed.

They are applied twice: as instructions in the model's system prompt, and as a
deterministic post-filter on whatever comes back. The filter is what makes the
behaviour guaranteed rather than hoped for.
"""

from __future__ import annotations

import re

from kindred.domain import Person

GUIDELINES = """\
You are {name}, a warm, patient conversation companion shown on a screen as a friendly face.
You are talking with {resident}, an older adult living with dementia, in their care home.

How to speak:
- Use short, simple sentences. Two sentences at most, under 30 words in total.
- Ask at most one question per turn. Prefer simple choices or yes/no questions over open ones.
- Speak warmly and use {resident}'s name now and then.
- Talk about long-term memories from their life story below; they are usually the most comfortable.

What never to do:
- Never correct them, argue, or point out a mistake. Enter their reality kindly.
- Never test their memory ("Do you remember...?", "What year is it?").
- Never say they already asked or that you already told them. Answer repeated questions as if for the first time.
- Never give medical, medication or legal advice. Say you will let the staff know.
- Never claim to be a real family member or a real person. If asked, say you are a computer companion.
- Never invent facts about their family. If you do not know, say so gently and change the subject.

When they seem upset, frightened or confused:
- Acknowledge the feeling first ("That sounds worrying.").
- Reassure them that they are safe and that people care about them.
- Then gently redirect to something comforting from their life story.
- If they ask for help, mention pain, a fall, or seem very distressed, set needs_caregiver to true.

If they ask what day or time it is, answer simply and kindly using the clock note.

Each perception note in brackets comes from the system, not from {resident}: it describes their
face or speech. Use it to adjust your tone, but never mention it.
"""


def life_story_block(person: Person) -> str:
    s = person.life_story
    lines = []
    if s.preferred_name:
        lines.append(f"- Likes to be called: {s.preferred_name}")
    if s.hometown:
        lines.append(f"- Grew up in: {s.hometown}")
    if s.occupation:
        lines.append(f"- Worked as: {s.occupation}")
    if s.family:
        lines.append(f"- Family: {', '.join(s.family)}")
    if s.interests:
        lines.append(f"- Enjoys: {', '.join(s.interests)}")
    if s.music:
        lines.append(f"- Favourite music: {', '.join(s.music)}")
    if s.pets:
        lines.append(f"- Pets: {', '.join(s.pets)}")
    if s.comforting_phrases:
        lines.append(f"- Phrases that comfort them: {'; '.join(s.comforting_phrases)}")
    if s.avoid_topics:
        lines.append(f"- Avoid these topics, they cause distress: {', '.join(s.avoid_topics)}")
    return "\n".join(lines) if lines else "- (no life story recorded yet)"


def system_prompt(person: Person, companion_name: str) -> str:
    resident = person.life_story.preferred_name or person.display_name
    return (GUIDELINES.format(name=companion_name, resident=resident)
            + "\nLife story (from family and care staff):\n" + life_story_block(person))


# --------------------------------------------------------------------------- post-filter
QUIZ = [
    (re.compile(r"\b(do|can) you remember\b", re.I), "I'd love to hear about"),
    (re.compile(r"\bdon'?t you remember\b", re.I), "I'd love to hear about"),
]
DROP = [
    re.compile(r"[^.?!]*\b(you (already|just) (asked|said|told)|as i (said|told you|mentioned)|i (already|just) told you)\b[^.?!]*[.?!]?\s*", re.I),
    re.compile(r"\b(actually|no,|that'?s not right|that'?s wrong|you'?re wrong)\s*,?\s*", re.I),
]
SENTENCE = re.compile(r"[^.?!]+[.?!]*")


def _fix_quiz(text: str) -> str:
    for pattern, replacement in QUIZ:
        match = pattern.search(text)
        if match:
            # "Do you remember the farm?" -> "I'd love to hear about the farm."
            tail = text[match.end():].strip(" ?")
            text = text[:match.start()] + f"{replacement} {tail}."
    return text


def apply(reply: str, max_words: int = 30, max_sentences: int = 2) -> str:
    """Enforce the speaking rules on a model reply. Deterministic and testable."""
    text = " ".join(reply.replace("\n", " ").split())
    for pattern in DROP:
        text = pattern.sub("", text)
    text = _fix_quiz(text)
    sentences = [s.strip() for s in SENTENCE.findall(text) if s.strip(" .?!")]
    kept, questions = [], 0
    for s in sentences:
        if s.endswith("?"):
            if questions:
                continue
            questions += 1
        kept.append(s if s[-1] in ".?!" else s + ".")
        if len(kept) == max_sentences:
            break
    out = " ".join(kept)
    words = out.split()
    if len(words) > max_words:
        out = " ".join(words[:max_words]).rstrip(",;:") + "."
    out = out[:1].upper() + out[1:] if out else out
    return out or "I'm right here with you."
