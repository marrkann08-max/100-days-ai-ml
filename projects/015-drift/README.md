# Day 015 — Drift

Sixty little cars line up on a track. Each has a tiny neural network for a brain and has never seen a road before. Most drive straight into the grass. The few that make it furthest become the parents of the next generation, and within a handful of generations the pack is racing round corners.

Nobody shows them how to drive. There are no examples and no labels, only **neuroevolution**: random brains, survival of whoever gets furthest, and a little mutation. You can draw your own track with the mouse and see whether the champion can drive it.

![Generation 8: the leader (yellow) senses the road with seven rays while the pack follows](assets/preview.png)

## Run it

Python 3.11 or newer. Tested on Windows 11 with Python 3.14.5.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m drift
```

After setup, Windows users can also double-click `run.cmd`.

## Try these first

1. Watch generation 0: nearly every car crashes within seconds. By generation 5 or so, some finish a lap.
2. Press **C** to race only the champion, then **N** for a new random track it has never seen. Sometimes it nails it; sometimes it crashes on a kind of corner it has never met.
3. **Drag** to draw your own loop (keep it wider than a hairpin) and press **C** again to test the champion on it.
4. Press **F** to train 10 generations on your track off screen, and watch it get better at that specific shape.

| Key | Action |
| --- | --- |
| Drag | Draw a new track (closed loop) |
| N | New random track |
| C | Switch between evolving all 60 cars / racing only the champion |
| F | Train 10 more generations instantly |
| ↑ / ↓ | Faster / slower |
| R | Show / hide the leader's sensor rays |
| S / L | Save the champion to `champions/`, or load the newest one and race it on the current track |

## How it works

**Senses.** Each car casts 7 rays (−75° to +75°) and measures how far it can see before the road ends, up to 160 px. With its own speed, that's 8 numbers.

**Brain.** 8 inputs → 10 hidden (tanh) → 2 outputs: steering and throttle. That's 112 weights, and those weights are the car's whole genome.

**Fitness.** How far round the track the car gets before leaving the road or going backwards, measured along the centre line in laps, plus a small bonus for finishing two laps quickly.

**Evolution.** After everyone has crashed or finished:
- the best 6 survive unchanged (elitism),
- the rest are children of two parents from the top 20%: each weight comes from one parent at random (uniform crossover), and 20% of the weights get Gaussian noise (mutation).

All 60 cars are simulated together as NumPy arrays, so a generation on a full track takes about a second.

## Results: does it generalise?

Each population was evolved for 25 generations, and its champion then raced on 20 random tracks it had never seen (`python benchmark.py`):

| Trained on | Unseen tracks finished (2 laps) | Median laps |
| --- | --- | --- |
| 1 track | 5% | 0.03 |
| 3 tracks | 45% | 1.26 |

Trained on a single track for 25 generations, the champion is good there and crashes almost immediately anywhere else (but see the equal-budget control below). Training on three different tracks forces it to learn something closer to "stay between the edges", and it finishes nearly half of the new tracks. That's overfitting in a form you can watch.

### Is it the variety, or just more practice?

`curriculum.py` extends the comparison to 1, 2, 3 and 5 training tracks, and adds a control: one track, trained 5× longer, so it runs as many races as the 5-track population ([table](results/training_tracks.md)):

| Training | Unseen tracks finished | Median laps (of 2) | Races while training |
| --- | ---: | ---: | ---: |
| 1 track | 5% | 0.03 | 25 |
| 2 tracks | 30% | 0.65 | 50 |
| 3 tracks | 45% | 1.26 | 75 |
| 5 tracks | **70%** | 2.00 | 125 |
| 1 track, 5× longer | **65%** | 2.00 | 125 |

This changed my mind. More tracks help, but most of the gain above is simply **more training**: the single-track driver catches up almost completely when it gets the same number of races. After 25 generations it hadn't memorised its track yet, it was just under-trained. Variety adds about 5 points on top. The honest comparison is at equal budget, which the original 1-vs-3 table wasn't.

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

The tests check ray distances in a straight corridor, network shapes and ranges, lap progress wrapping round the loop, elites surviving unchanged, and that evolution produces a car that completes a lap.
