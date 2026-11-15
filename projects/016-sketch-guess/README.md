# Day 016 — Sketch Guess

Start drawing and it starts guessing. Sketch Guess recognises 12 kinds of doodles (circle, square, triangle, star, heart, spiral, zigzag, house, smiley, arrow, lightning and moon) and updates its guess as you draw, usually before you've finished.

There's no dataset to download. It **makes its own training data**: a "virtual hand" draws thousands of doodles with wobbly lines, uneven proportions, tilted angles and gaps where the pen didn't quite close. A small neural network learns from those in about 15 seconds. If it gets your drawing wrong, press **Tab** to tell it what you meant, and it learns that too.

![A wobbly house, recognised at 100%, with the 28 × 28 image the model actually sees](assets/preview.png)

## Run it

Python 3.11 or newer. Tested on Windows 11 with Python 3.14.5.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m sketch
```

The first launch trains the model (about 15 s) and caches it in `models/`. After setup, Windows users can also double-click `run.cmd`.

## Try these first

1. Draw a house. Watch the guess change as you go: often "square" first, then "house" once the roof goes on.
2. Draw a moon, then a circle. They start the same way, so see when it tells them apart.
3. Draw something your own way, for example a star in one continuous line. If it's wrong, press **Tab**, pick the right answer with the arrow keys and press **Enter**. Draw it again.

| Key | Action |
| --- | --- |
| Drag | Draw |
| Z | Undo the last stroke |
| Space / C | Clear |
| Tab | Teach it what this drawing is |
| X | Forget everything you taught it |

## How it works

**Synthetic doodles** (`doodles.py`). Each class is a recipe of strokes in a unit box. A house is a square, a roof and a door. Each copy is drawn by a virtual hand:
- random rotation, shear, stretch and position,
- smooth "hand shake" noise along every line (a random walk that drifts back so the ends still meet),
- per-class variation: circles that don't quite close, spirals with more or fewer turns, zigzags with 4–6 points,
- random pen thickness.

**Preprocessing.** Mouse drawings and synthetic doodles go through exactly the same `rasterise()`: centre the drawing, scale it to fit, draw it at 112 px and shrink to 28 × 28. Position and size stop mattering, and the model can't tell the two sources apart.

**Model.** A multilayer perceptron from scikit-learn: 784 pixels → 256 → 128 → 12 classes, trained on 6,000 doodles.

**Guessing early.** 40% of the training doodles are cut off part-way, keeping only the first 30–90% of the ink in drawing order. That's what a drawing looks like while you're still making it.

**Teaching it.** Your labelled drawing is copied 30 times with small random distortions, and the network takes a few extra gradient steps on those copies (`partial_fit`). It adapts in under a second without retraining from scratch.

## Results: how early can it guess?

Accuracy on 720 fresh doodles (60 per class) when only the first part of the ink has been drawn (`python benchmark.py`):

| Trained on | 25% drawn | 50% drawn | 75% drawn | Finished |
| --- | --- | --- | --- | --- |
| finished drawings only | 14% | 37% | 74% | 100% |
| **+ 40% cut-off drawings** | **42%** | **86%** | **85%** | **99%** |

Training on unfinished drawings more than doubles accuracy at the halfway point and costs almost nothing on finished ones. The per-class table in `results/early_guess.md` shows the hard cases. A **smiley** is just a circle until the eyes and mouth go in, and a **circle** looks like a moon or a spiral until it closes. Those really are ambiguous, and a person would hesitate too.

## Results: turning the page, and a forgetting bug

`rotation.py` rotates fresh doodles by larger angles than it was trained on (training only tilts them by about ±10°) ([table](results/rotation.md)):

| Rotation | 0° | 15° | 30° | 45° | 90° | 180° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 98% | 93% | 75% | 51% | 45% | 47% |

A multilayer perceptron sees pixels, not shapes, so a rotated drawing is a different picture to it. Past 30° it is close to guessing among the shapes that happen to look similar upside down.

The same study then used the **Tab / teach** feature to show it 5 upside-down houses, and found a real bug:

| | Upside-down houses | Ordinary doodles |
| --- | ---: | ---: |
| before teaching | 0% | 98% |
| after teaching 5, new examples only (old version) | 100% | **8%** |
| after teaching 5, with rehearsal (now) | 86% | **99%** |

Training only on the new examples pulled every output towards "house", so it forgot everything else (*catastrophic forgetting*). `teach()` now **rehearses**: each round also replays 20 fresh synthetic doodles per class. It still learns the new style and keeps what it knew. A test checks that teaching three odd drawings leaves accuracy on normal doodles above 85%.

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

The tests check that rasterising ignores position and size, that every class draws, that partial drawings keep drawing order, that accuracy on fresh doodles is above 90%, that guesses come back sorted, and that teaching moves the model towards your label.
