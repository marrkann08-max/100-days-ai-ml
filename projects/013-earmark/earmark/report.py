"""Benchmark: accuracy vs. noise and clip length, plus a figure showing how a match looks."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .fingerprint import HOP, Database, add_noise, peaks, spectrogram
from .songs import RATE, library

SNRS = [20, 10, 5, 0, -5, -10]
LENGTHS = [1, 2, 3, 5]


def run_benchmark(out: Path, clips=64, seed=0):
    out.mkdir(exist_ok=True)
    lib = library()
    db = Database()
    for title, audio in lib.items():
        db.add(title, audio)
    titles = list(lib)
    rng = np.random.default_rng(seed)
    table = {}
    for secs in LENGTHS:
        for snr in SNRS:
            ok = 0
            for i in range(clips):
                title = titles[i % len(titles)]
                song = lib[title]
                start = int(rng.integers(0, len(song) - secs * RATE))
                m = db.identify(add_noise(song[start:start + secs * RATE], snr, rng))
                ok += m is not None and m.title == title and abs(m.offset_s - start / RATE) < 0.1
            table[secs, snr] = ok / clips
        print(f"{secs}s clips: " + "  ".join(f"{snr:>3} dB {table[secs, snr]:4.0%}" for snr in SNRS))

    lines = ["| Clip length | " + " | ".join(f"{s} dB" for s in SNRS) + " |",
             "| --- |" + " --- |" * len(SNRS)]
    for secs in LENGTHS:
        lines.append(f"| {secs} s | " + " | ".join(f"{table[secs, s]:.0%}" for s in SNRS) + " |")
    (out / "benchmark.md").write_text(
        f"Correct song **and** correct position (within 0.1 s), {clips} random clips per cell, "
        f"{len(lib)} songs in the library.\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    figure(lib, db, out / "how_it_matches.png")
    return table


def run_robustness(out: Path, clips=64, secs=3, seed=1):
    """Accuracy on 3-second clips after each distortion (no added noise)."""
    from .distort import DISTORTIONS
    out.mkdir(exist_ok=True)
    lib = library()
    db = Database()
    for title, audio in lib.items():
        db.add(title, audio)
    titles = list(lib)
    rows = []
    for name, fn in DISTORTIONS.items():
        rng = np.random.default_rng(seed)
        ok = 0
        for i in range(clips):
            title = titles[i % len(titles)]
            song = lib[title]
            start = int(rng.integers(0, len(song) - secs * RATE))
            m = db.identify(fn(song[start:start + secs * RATE]))
            ok += m is not None and m.title == title
        rows.append((name, ok / clips))
        print(f"{name:<16} {ok / clips:4.0%}")
    (out / "robustness.md").write_text(
        f"Correct song from a {secs}-second clip after each distortion, {clips} clips each.\n\n"
        "| Distortion | Accuracy |\n| --- | ---: |\n" + "".join(f"| {n} | {a:.0%} |\n" for n, a in rows),
        encoding="utf-8")
    return dict(rows)


def figure(lib, db, path):
    title = "Night Bus 42"
    song = lib[title]
    start = 12 * RATE
    clip = add_noise(song[start:start + 3 * RATE], 0, np.random.default_rng(1))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), facecolor="#101218")
    for a in ax:
        a.set_facecolor("#101218")
        a.tick_params(colors="#9aa4b8")
        for s in a.spines.values():
            s.set_color("#333a48")
    spec = spectrogram(clip)
    ax[0].imshow(spec, origin="lower", aspect="auto", cmap="magma",
                 extent=[0, spec.shape[1] * HOP / RATE, 0, RATE / 2])
    t, f = peaks(spec)
    ax[0].scatter(t * HOP / RATE, f * RATE / 1024, s=10, c="#7ee8c8")
    ax[0].set_title("3 s clip at 0 dB noise, with its peaks", color="#e6e9f0")
    ax[0].set_xlabel("seconds", color="#9aa4b8")
    ax[0].set_ylabel("Hz", color="#9aa4b8")

    per_song = db.offsets(clip)
    right = per_song[title]
    wrong_title = max((k for k in per_song if k != title), key=lambda k: per_song[k].most_common(1)[0][1])
    for a, name, counter, colour in ((ax[1], title, right, "#ffbe5a"), (ax[2], wrong_title, per_song[wrong_title], "#6b7a99")):
        offs = np.array(list(counter.elements())) * HOP / RATE
        a.hist(offs, bins=np.arange(-1, 31, 0.1), color=colour)
        a.set_title(f'"{name}": matching hashes by offset', color="#e6e9f0")
        a.set_xlabel("song time - clip time (s)", color="#9aa4b8")
    ymax = max(ax[1].get_ylim()[1], ax[2].get_ylim()[1])
    ax[1].set_ylim(0, ymax)
    ax[2].set_ylim(0, ymax)
    ax[1].annotate("all agree: the clip\nstarts at 12.0 s", xy=(12, right.most_common(1)[0][1]), xytext=(17, ymax * 0.7),
                   color="#ffbe5a", arrowprops=dict(color="#ffbe5a", arrowstyle="->"))
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
