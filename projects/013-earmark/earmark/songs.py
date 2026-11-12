"""A small library of original songs, composed and synthesised in code.

Each song gets a key, tempo, chord progression, melody, bass line and drum
pattern from its own random seed, so every song is different but repeatable.
"""
import numpy as np

RATE = 11025          # samples per second (plenty for fingerprinting)
SCALES = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10], "dorian": [0, 2, 3, 5, 7, 9, 10]}
TITLES = ["Glass Harbour", "Copper Moth", "Night Bus 42", "Paper Lanterns", "Static Bloom", "Low Orbit",
          "Rain on Tin", "Velvet Circuit", "Northbound", "Salt & Neon", "Half Moon Arcade", "Quiet Engines",
          "Lemon Static", "Hollow Pines", "Signal Fire", "Blue Hour"]


def _note(freq, dur, kind, rate=RATE):
    t = np.arange(int(dur * rate)) / rate
    if kind == "pluck":
        wave = np.sin(2 * np.pi * freq * t) + 0.5 * np.sin(4 * np.pi * freq * t) + 0.25 * np.sin(6 * np.pi * freq * t)
        env = np.exp(-t * 6)
    elif kind == "pad":
        wave = np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(2 * np.pi * freq * 1.005 * t)
        env = np.minimum(1, t * 8) * np.minimum(1, (dur - t) * 8)
    else:  # bass
        wave = np.sign(np.sin(2 * np.pi * freq * t)) * 0.6 + np.sin(2 * np.pi * freq * t)
        env = np.exp(-t * 3)
    return wave * env


def _drum(kind, rate=RATE, rng=None):
    t = np.arange(int(0.2 * rate)) / rate
    if kind == "kick":
        return np.sin(2 * np.pi * (60 + 90 * np.exp(-t * 30)) * t) * np.exp(-t * 18)
    noise = (rng or np.random.default_rng(0)).standard_normal(len(t))
    return noise * np.exp(-t * (40 if kind == "hat" else 15)) * (0.3 if kind == "hat" else 0.7)


def midi(n):
    return 440.0 * 2 ** ((n - 69) / 12)


def compose(seed, seconds=30, rate=RATE):
    rng = np.random.default_rng(seed)
    scale = SCALES[list(SCALES)[seed % 3]]
    root = 50 + int(rng.integers(0, 12))
    bpm = int(rng.integers(84, 136))
    beat = 60 / bpm
    prog = rng.choice(7, 4, replace=True)
    out = np.zeros(int(seconds * rate) + rate)

    def place(sound, at, gain):
        i = int(at * rate)
        j = min(len(out), i + len(sound))
        if i < len(out):
            out[i:j] += gain * sound[: j - i]

    t, bar = 0.0, 0
    motif = rng.integers(0, 7, 8)
    while t < seconds:
        degree = int(prog[bar % 4])
        chord = [root + scale[(degree + k) % 7] + 12 * ((degree + k) // 7) for k in (0, 2, 4)]
        for n in chord:
            place(_note(midi(n), 4 * beat, "pad"), t, 0.12)
        for b in range(4):
            place(_note(midi(chord[0] - 12), beat * 0.9, "bass"), t + b * beat, 0.25)
            place(_drum("kick"), t + b * beat, 0.5 if b % 2 == 0 else 0.0)
            place(_drum("snare", rng=rng), t + b * beat, 0.0 if b % 2 == 0 else 0.4)
            for h in range(2):
                place(_drum("hat", rng=rng), t + (b + h / 2) * beat, 0.25)
        steps = motif if bar % 2 == 0 else (motif + rng.integers(-1, 2, 8)) % 7
        for k, s in enumerate(steps):
            if rng.random() < 0.8:
                n = root + 12 + scale[(int(s) + degree) % 7]
                place(_note(midi(n), beat / 2 * 1.2, "pluck"), t + k * beat / 2, 0.3)
        t += 4 * beat
        bar += 1
    out = out[: int(seconds * rate)]
    return (out / np.abs(out).max() * 0.9).astype(np.float32)


def library(n=16, seconds=30):
    return {TITLES[i]: compose(i, seconds) for i in range(n)}
