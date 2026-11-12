# Day 013 — Earmark

Name a song from three seconds of noisy audio, the way Shazam does, built from scratch in about 120 lines of NumPy.

Earmark doesn't learn what music sounds like. It turns every song into a **constellation of loud points** in time and frequency, hashes pairs of those points, and looks for a song whose hashes line up with the clip's at one consistent time offset. That's enough to pick the right song out of a noisy clip, and to say where in the song the clip starts.

The library is 16 original songs (chords, melody, bass and drums) that Earmark composes and synthesises itself from a seed, so there's nothing to download and no copyright to worry about.

![A 0 dB clip, its peaks, and the offset histogram for the right and wrong songs](results/how_it_matches.png)

## Run it

Python 3.11 or newer. Tested on Windows 11 with Python 3.14.5.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m earmark demo
```

| Command | What it does |
| --- | --- |
| `demo [--snr 5] [--seconds 3]` | Plays a noisy clip from a random song through your speakers, then names it and says where it starts |
| `export` | Writes all 16 songs to `songs/` as WAV files |
| `identify FILE.wav ...` | Names the song in one or more WAV files: any sample rate, mono or stereo. Record a clip on your phone, save it as WAV, and drop it in. |
| `listen` | Records from the microphone every 4 s and names whatever is playing. Play a song from `songs/` on your phone next to the laptop. |
| `benchmark` | Accuracy vs. noise and clip length, written to `results/` |
| `robustness` | Accuracy after echo, a phone speaker, clipping and speed changes, written to `results/robustness.md` |

After setup, `run.cmd` runs the demo.

## How it works

1. **Spectrogram.** Audio is cut into 93 ms windows (1024 samples at 11 kHz, every 23 ms), and each window is turned into loudness per frequency with an FFT.
2. **Constellation.** Only points that are the loudest in their 15 × 15 neighbourhood *and* in the top 10% overall are kept. Noise raises the floor, but the strongest notes still stick out, and volume changes don't move them.
3. **Hashes.** Each peak is paired with the next 6 peaks within 1.4 s. The pair becomes a hash `(freq₁, freq₂, gap)`, stored with the anchor's time. One hash is weak evidence, but thousands together are hard to fake.
4. **Voting by offset.** For each clip hash found in the database, compute `song time − clip time`. For the right song, most matches agree on one offset: the moment the clip starts. Wrong songs give a flat scatter. The song with the tallest spike wins.

The 16 songs give about 125,000 hashes, indexed in about a second.

## Results

Correct song **and** correct position (within 0.1 s), 64 random clips per cell (from `python -m earmark benchmark`):

| Clip length | 20 dB | 10 dB | 5 dB | 0 dB | −5 dB | −10 dB |
| --- | --- | --- | --- | --- | --- | --- |
| 1 s | 95% | 92% | 67% | 31% | 14% | 3% |
| 2 s | 100% | 98% | 91% | 64% | 25% | 2% |
| 3 s | 98% | 98% | 95% | 75% | 36% | 12% |
| 5 s | 100% | 100% | 98% | 86% | 59% | 20% |

At 0 dB the noise is as loud as the music, and 3 seconds are still right three times out of four. Longer clips help a lot, because every extra second adds more votes at the true offset while wrong songs stay flat.

### What breaks it

Noise is not the only thing between a speaker and a microphone. `python -m earmark robustness` runs 3-second clips through each kind of damage with no added noise:

| Distortion | Accuracy |
| --- | ---: |
| none | 100% |
| 30 dB quieter | 100% |
| phone speaker (300 Hz–3.4 kHz only) | 100% |
| echo (3 bounces, 120 ms apart) | 100% |
| turned up until it clips | 100% |
| played 1% faster | 92% |
| played 3% faster | **19%** |

Volume, filtering, echo and clipping all leave the loudest peaks where they were, so the hashes survive. Speed is the weak spot: 3% faster moves every peak up a few frequency bins and squeezes every time gap, so the exact `(f1, f2, Δt)` hashes stop matching. That is why a DJ's pitch-shifted mix can fool simple fingerprinting.

## What I learned

- Throwing away 99% of the spectrogram makes matching *more* robust: the few strongest peaks are the part noise can't easily cover.
- The offset vote does most of the work. Individual hashes collide all the time, but random collisions don't agree on a time.
- Repetition in a song shows up as smaller spikes at the offsets of the repeated sections. You can see them in the middle chart.

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

The tests cover finding the right song and position, surviving noise and volume changes, shift-invariant hashes, the frequency of a pure tone, and silence matching nothing.
