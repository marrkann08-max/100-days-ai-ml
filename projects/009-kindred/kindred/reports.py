"""Caregiver session reports, generated from MongoDB.

A report is a Markdown file with figures, written for care staff and family:
what the conversation was about, how the person seemed, which topics brought a
smile, any alerts, and how this session compares with earlier weeks. Every
number comes from the database through the repositories and aggregation
pipelines. Nothing is typed in by hand.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from bson import ObjectId  # noqa: E402

from kindred.domain import Scope, Session, Speaker  # noqa: E402
from kindred.storage.store import MongoStore  # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e2dc"

DISCLAIMER = ("These are descriptive observations from one conversation with a computer companion. "
              "They are not a clinical assessment. Look for sustained changes from the person's own "
              "baseline over several weeks, and discuss concerns with the care team.")


def _style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _mood_figure(store: MongoStore, session: Session, path: Path) -> bool:
    utterances = [u for u in store.utterances.for_session(session.id) if u.speaker == Speaker.RESIDENT and u.affect]
    engagement = store.faces.engagement(session.id, bin_s=10)
    if not utterances and not engagement:
        return False
    t0 = session.started_at
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 4.2), sharex=True, gridspec_kw={"hspace": 0.45})
    ax = axes[0]
    _style(ax, "Mood in each of their turns (−1 negative, +1 positive)")
    xs = [(u.t_start - t0).total_seconds() / 60 for u in utterances]
    ys = [u.affect.get("valence", 0) for u in utterances]
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.plot(xs, ys, color=BLUE, linewidth=2, marker="o", markersize=6,
            markeredgecolor="white", markeredgewidth=1.5)
    for x, u in zip(xs, utterances):
        if u.affect.get("distress") or u.affect.get("help_request"):
            ax.annotate("alert", (x, u.affect.get("valence", 0)), textcoords="offset points", xytext=(0, -14),
                        ha="center", fontsize=8, color=INK)
    ax.set_ylim(-1.05, 1.05)
    ax = axes[1]
    _style(ax, "Smile while facing the screen (10-second windows, 0 to 1)")
    if engagement:
        ex = [(e["_id"] - t0).total_seconds() / 60 for e in engagement]
        ax.plot(ex, [e["smile"] for e in engagement], color=BLUE, linewidth=2)
    ax.set_ylim(0, 1)
    ax.set_xlabel("minutes into the conversation", fontsize=8, color=MUTED)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


def _trend_figure(rows: list[dict], path: Path) -> bool:
    if len(rows) < 2:
        return False
    # Fixed ranges keep small week-to-week noise from looking like a dramatic change.
    panels = [("speech_rate_wpm", "Speech rate (words per minute)", (0, 200)),
              ("pause_ratio", "Share of each turn spent pausing", (0, 1)),
              ("type_token_ratio", "Vocabulary variety (type-token ratio)", (0, 1)),
              ("mean_valence", "Average mood (−1 to +1)", (-1, 1))]
    fig, axes = plt.subplots(2, 2, figsize=(8, 4.8), gridspec_kw={"hspace": 0.6, "wspace": 0.3})
    weeks = [r["_id"] for r in rows]
    for ax, (key, title, limits) in zip(axes.flat, panels):
        _style(ax, title)
        values = [r.get(key) or 0 for r in rows]
        ax.set_ylim(limits[0], max(limits[1], max(values) * 1.1))
        if limits[0] < 0:
            ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.plot(weeks, values, color=BLUE, linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"{values[-1]:.2f}" if abs(values[-1]) < 10 else f"{values[-1]:.0f}",
                    (weeks[-1], values[-1]), textcoords="offset points", xytext=(6, 0),
                    va="center", fontsize=8, color=INK)
        ax.set_xticks(weeks[::max(1, len(weeks) // 3)])
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        for label in ax.get_xticklabels():
            label.set_fontsize(7)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}:{s:02d}"


def narrative(summary_lines: list[str], use_llm: bool = False, backend=None) -> str:
    """A short plain-language note for the care team.

    The template version is always available. With ``use_llm`` the note is
    written by the configured language model from the structured summary only:
    no transcript is sent.
    """
    template = " ".join(summary_lines)
    if not use_llm:
        return template
    from kindred.dialogue.backends import LLMBackend

    llm = backend or LLMBackend()
    if backend is None and not llm.url:
        return template
    payload = {
        "model": llm.model, "max_tokens": 300,
        "messages": [
            {"role": "system", "content": ("You write short, warm, factual notes for care-home staff about a resident's "
                                           "conversation with a computer companion. Three sentences at most. Do not "
                                           "speculate about diagnosis or decline. Use only the facts given.")},
            {"role": "user", "content": "Facts:\n- " + "\n- ".join(summary_lines)},
        ],
    }
    try:
        choice = llm.post(payload)["choices"][0]
        if choice.get("finish_reason") == "content_filter":
            return template
        return (choice["message"]["content"] or template).strip()
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return template


def session_report(store: MongoStore, session_id: ObjectId, out_dir: Path, use_llm: bool = False) -> Path:
    session = store.sessions.get(session_id)
    if session is None:
        raise KeyError(f"no session {session_id}")
    resident = store.persons.get(session.resident_id)
    name = resident.life_story.preferred_name or resident.display_name
    summary = session.summary
    utterances = store.utterances.for_session(session.id)
    alerts = store.alerts.find({"session_id": session.id}, sort=[("ts", 1)])
    trends = store.sessions.trends(session.resident_id)
    topics = store.sessions.topic_effects(session.resident_id)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"session-{session.started_at:%Y%m%d-%H%M}"
    mood_png = out_dir / f"{stem}-mood.png"
    trend_png = out_dir / f"{stem}-trends.png"
    has_mood = _mood_figure(store, session, mood_png)
    has_trend = _trend_figure(trends, trend_png)

    lines = [f"# Conversation report: {name}", ""]
    meta = f"{session.started_at:%A %d %B %Y, %H:%M} UTC · {session.mode.value} mode · replies by {session.backend or 'n/a'}"
    lines += [meta, ""]
    if session.synthetic:
        lines += ["> **Synthetic demo data.** This session was generated by `kindred demo`; "
                  "no real person took part.", ""]
    lines += [f"> {DISCLAIMER}", ""]

    facts = []
    if summary:
        facts.append(f"{name} talked with the companion for {summary.duration_s / 60:.0f} minutes "
                     f"and took {summary.resident_turns} turns ({summary.words} words).")
        mood = "positive" if summary.mean_valence > 0.15 else "negative" if summary.mean_valence < -0.15 else "mixed or calm"
        facts.append(f"Overall mood seemed {mood} (average {summary.mean_valence:+.2f}).")
        if summary.positive_topics:
            facts.append(f"Topics that brought a positive response: {', '.join(summary.positive_topics)}.")
        if summary.repetitions:
            facts.append(f"{summary.repetitions} question(s) or statement(s) were repeated.")
        if summary.distress_events:
            facts.append(f"{summary.distress_events} moment(s) of distress or a request for help were flagged for staff.")
        lines += ["## Summary", "", narrative(facts, use_llm), ""]
        lines += ["## At a glance", "", "| Measure | This session |", "|---|---|",
                  f"| Length | {summary.duration_s / 60:.1f} min |",
                  f"| Their turns / companion turns | {summary.resident_turns} / {summary.avatar_turns} |",
                  f"| Speech rate | {summary.speech_rate_wpm:.0f} words/min |",
                  f"| Share of turns spent pausing | {summary.pause_ratio:.0%} |",
                  f"| Vocabulary variety (type-token ratio) | {summary.type_token_ratio:.2f} |",
                  f"| Fillers (um, uh, you know) | {summary.filler_rate:.1%} of words |",
                  f"| Repeated questions or statements | {summary.repetitions} |",
                  f"| Face visible to the camera | {summary.face_presence:.0%} of the time |",
                  f"| Distress or help requests | {summary.distress_events} |", ""]

    if has_mood:
        lines += ["## Mood through the conversation", "", f"![Mood and smile over time]({mood_png.name})", ""]

    if alerts:
        lines += ["## Alerts raised", "", "| Time | Kind | What happened | Seen by staff |", "|---|---|---|---|"]
        for a in alerts:
            lines.append(f"| {_fmt_time((a.ts - session.started_at).total_seconds())} | {a.kind} | {a.message} | "
                         f"{'yes' if a.acknowledged else 'not yet'} |")
        lines.append("")

    lines += ["## Conversation", ""]
    if not session.allows(Scope.TRANSCRIPTS):
        lines += ["Transcripts are not recorded for this person (no consent for the *transcripts* scope).", ""]
    lines += ["| Time | Who | What was said | Mood | Notes |", "|---|---|---|---|---|"]
    for u in utterances:
        who = name if u.speaker == Speaker.RESIDENT else "Companion"
        text = (u.text or "*[not recorded]*").replace("|", "\\|")
        mood = f"{u.affect['valence']:+.2f}" if "valence" in u.affect else ""
        cues = "; ".join(u.language.get("cues", []) + u.affect.get("cues", []))
        lines.append(f"| {_fmt_time((u.t_start - session.started_at).total_seconds())} | {who} | {text} | {mood} | {cues} |")
    lines.append("")

    if has_trend:
        lines += ["## Week by week", "",
                  f"Averages of {sum(r['sessions'] for r in trends)} sessions over {len(trends)} weeks.", "",
                  f"![Weekly trends]({trend_png.name})", ""]
    if topics:
        lines += ["## Topics that tend to land well (all sessions)", "", "| Topic | Sessions with a positive response |",
                  "|---|---|"] + [f"| {t['_id']} | {t['sessions']} |" for t in topics[:8]] + [""]

    lines += ["---", f"Generated by Kindred on {datetime.now():%Y-%m-%d %H:%M} from the `{store.settings.database}` database."]
    path = out_dir / f"{stem}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
