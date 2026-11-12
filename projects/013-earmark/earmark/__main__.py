"""Earmark command line.

    python -m earmark demo            play a noisy clip from a random song and name it
    python -m earmark listen          play songs from your phone/speaker; it listens on the mic
    python -m earmark benchmark       accuracy vs. noise level -> results/
    python -m earmark robustness      accuracy after echo, a phone speaker, clipping, speed changes -> results/
    python -m earmark identify F.wav  name the song in a WAV file (any sample rate, mono or stereo)
    python -m earmark export          write the songs as WAV files to songs/ (to play from another device)
"""
import argparse
import time
import wave
from pathlib import Path

import numpy as np

from .fingerprint import Database, add_noise
from .songs import RATE, library

ROOT = Path(__file__).resolve().parent.parent


def build():
    started = time.time()
    lib = library()
    db = Database()
    for title, audio in lib.items():
        db.add(title, audio)
    print(f"indexed {len(lib)} songs, {sum(map(len, db.index.values())):,} hashes in {time.time() - started:.1f}s")
    return lib, db


def demo(args):
    import sounddevice as sd
    lib, db = build()
    rng = np.random.default_rng()
    title = rng.choice(list(lib))
    song = lib[title]
    start = int(rng.integers(0, len(song) - args.seconds * RATE))
    clip = add_noise(song[start:start + args.seconds * RATE], args.snr, rng)
    clip /= np.abs(clip).max()
    print(f"playing {args.seconds}s with noise at {args.snr} dB ...")
    sd.play(clip * 0.8, RATE)
    sd.wait()
    m = db.identify(clip)
    print(f"\nheard:    {m.title}  at {m.offset_s:.1f}s  ({m.votes} matching hashes, {m.confidence:.1f}x the runner-up)")
    print(f"actually: {title}  at {start / RATE:.1f}s")


def listen(args):
    import sounddevice as sd
    _, db = build()
    print(f"listening for {args.seconds}s per try. Play a song from songs/ near the mic. Ctrl+C to stop.")
    while True:
        rec = sd.rec(int(args.seconds * RATE), samplerate=RATE, channels=1, dtype="float32")
        sd.wait()
        m = db.identify(rec[:, 0])
        if m is None or m.votes < 8 or m.confidence < 2:
            print("  ... not sure yet")
        else:
            print(f"  {m.title}  at {m.offset_s:.1f}s  ({m.votes} hashes, {m.confidence:.1f}x runner-up)")


def read_wav(path):
    """Mono float32 at the library's sample rate, from a 8/16/32-bit PCM WAV file."""
    from scipy.signal import resample_poly
    with wave.open(str(path), "rb") as w:
        rate, width, chans = w.getframerate(), w.getsampwidth(), w.getnchannels()
        raw = w.readframes(w.getnframes())
    if width == 1:
        audio = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    elif width in (2, 4):
        dtype = "<i2" if width == 2 else "<i4"
        audio = np.frombuffer(raw, dtype).astype(np.float32) / float(2 ** (8 * width - 1))
    else:
        raise SystemExit(f"{path}: {8 * width}-bit WAV is not supported; save it as 16-bit")
    audio = audio.reshape(-1, chans).mean(axis=1)
    if rate != RATE:
        g = np.gcd(rate, RATE)
        audio = resample_poly(audio, RATE // g, rate // g).astype(np.float32)
    return audio


def identify(args):
    _, db = build()
    for path in args.files:
        m = db.identify(read_wav(path))
        if m is None or m.votes < 8 or m.confidence < 2:
            print(f"{path}: no confident match")
        else:
            print(f"{path}: {m.title} at {m.offset_s:.1f}s ({m.votes} hashes, {m.confidence:.1f}x runner-up)")


def export(_):
    out = ROOT / "songs"
    out.mkdir(exist_ok=True)
    for title, audio in library().items():
        path = out / (title.replace(" ", "_").replace("&", "and") + ".wav")
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes((audio * 32767).astype("<i2").tobytes())
    print("wrote", len(list(out.glob("*.wav"))), "songs to", out)


def benchmark(args):
    from .report import run_benchmark
    run_benchmark(ROOT / "results", clips=args.clips)


def robustness(args):
    from .report import run_robustness
    run_robustness(ROOT / "results", clips=args.clips)


def main():
    ap = argparse.ArgumentParser(prog="earmark")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--snr", type=float, default=5)
    d.add_argument("--seconds", type=int, default=3)
    li = sub.add_parser("listen")
    li.add_argument("--seconds", type=int, default=4)
    b = sub.add_parser("benchmark")
    b.add_argument("--clips", type=int, default=64)
    i = sub.add_parser("identify")
    i.add_argument("files", nargs="+")
    r = sub.add_parser("robustness")
    r.add_argument("--clips", type=int, default=64)
    sub.add_parser("export")
    args = ap.parse_args()
    {"demo": demo, "listen": listen, "benchmark": benchmark, "robustness": robustness, "identify": identify, "export": export}[args.cmd](args)


main()
