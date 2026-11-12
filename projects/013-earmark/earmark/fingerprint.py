"""Shazam-style audio fingerprinting (after Wang, "An Industrial-Strength Audio Search Algorithm", 2003).

1. Spectrogram: how loud each frequency is in each 93 ms window.
2. Constellation: keep only local peaks (louder than everything near them).
   Peaks survive noise, volume changes and cheap speakers.
3. Hashes: pair each peak with a few peaks just after it. The hash
   (freq1, freq2, time gap) is very specific; the time of the first peak is kept
   alongside it.
4. Matching: look up the clip's hashes. For the right song, the matches all
   agree on one offset (song time - clip time), giving a tall spike in a
   histogram. Wrong songs only get scattered, random matches.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter

from .songs import RATE

WINDOW, HOP = 1024, 256
FAN_OUT = 6                 # pairs per anchor peak
MAX_GAP = 60                # frames ahead to look for pair partners (~1.4 s)


def spectrogram(audio):
    """Log-magnitude spectrogram, shape (freq_bins, frames)."""
    audio = np.asarray(audio, np.float32)
    if len(audio) < WINDOW:
        audio = np.pad(audio, (0, WINDOW - len(audio)))
    frames = 1 + (len(audio) - WINDOW) // HOP
    idx = np.arange(WINDOW)[None, :] + HOP * np.arange(frames)[:, None]
    spec = np.abs(np.fft.rfft(audio[idx] * np.hanning(WINDOW), axis=1)).T
    return np.log1p(spec * 10)


def peaks(spec, size=(15, 15), min_level=None):
    """(time, freq) of local maxima that are also louder than the clip's typical level."""
    local = maximum_filter(spec, size=size) == spec
    if min_level is None:
        min_level = np.percentile(spec, 90)
    f, t = np.nonzero(local & (spec > min_level))
    order = np.argsort(t, kind="stable")
    return t[order], f[order]


def hashes(audio):
    """List of (hash, anchor_time) pairs."""
    t, f = peaks(spectrogram(audio))
    out = []
    for i in range(len(t)):
        made = 0
        for j in range(i + 1, len(t)):
            dt = t[j] - t[i]
            if dt == 0:
                continue
            if dt > MAX_GAP or made >= FAN_OUT:
                break
            out.append(((int(f[i]), int(f[j]), int(dt)), int(t[i])))
            made += 1
    return out


@dataclass
class Match:
    title: str
    votes: int          # matches agreeing on the best offset
    offset_s: float     # where in the song the clip starts
    confidence: float   # votes for the winner vs. the runner-up


class Database:
    def __init__(self):
        self.index = defaultdict(list)       # hash -> [(title, time)]
        self.titles = []

    def add(self, title, audio):
        self.titles.append(title)
        for h, t in hashes(audio):
            self.index[h].append((title, t))

    def offsets(self, clip):
        """For each song, a Counter of offset -> number of matching hashes."""
        per_song = defaultdict(Counter)
        for h, t in hashes(clip):
            for title, song_t in self.index.get(h, ()):
                per_song[title][song_t - t] += 1
        return per_song

    def identify(self, clip):
        per_song = self.offsets(clip)
        scored = sorted(((c.most_common(1)[0][1], c.most_common(1)[0][0], title)
                         for title, c in per_song.items()), reverse=True)
        if not scored:
            return None
        votes, offset, title = scored[0]
        runner = scored[1][0] if len(scored) > 1 else 0
        return Match(title, votes, offset * HOP / RATE, votes / max(runner, 1))


def add_noise(audio, snr_db, rng):
    """Mix in white noise so the signal-to-noise ratio is snr_db decibels."""
    p_signal = np.mean(audio ** 2)
    noise = rng.standard_normal(len(audio)) * np.sqrt(p_signal / 10 ** (snr_db / 10))
    return (audio + noise).astype(np.float32)
