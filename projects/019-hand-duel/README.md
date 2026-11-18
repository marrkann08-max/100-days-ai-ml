# Day 019 — Hand Duel

Rock, paper, scissors with your real hand, against an AI that learns your habits. The webcam reads your gesture, and the AI picks its move *before* you throw. Within a few rounds it's predicting you better than chance, because people are bad at being random.

Two small learners work together:
- **Gesture reader.** MediaPipe finds 21 points on your hand. You teach it your rock, paper and scissors in a few seconds, and a **k-nearest-neighbours** classifier, written from scratch, recognises them from then on.
- **Opponent.** It keeps frequency tables of what you threw after your last 1, 2 and 3 moves, trusts whichever table has been predicting you best lately, and plays what beats its prediction.

![The gesture reader seeing scissors, after 13 rounds against a player who cycles rock → paper → scissors. This frame uses the simulated hand from the tests, not a webcam image.](assets/preview.png)

## Run it

Python 3.11 or newer and a webcam. Tested on Windows 11 with Python 3.14.5.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m handduel
```

The first run downloads MediaPipe's hand model (about 7.5 MB) into `assets/`. No camera? Use `--demo` and play with the R/P/S keys. After setup, Windows users can also double-click `run.cmd`.

## How to play

1. **Teach it.** Hold up a fist and press **R**. It records 40 frames, so move your hand around a little while it does. Do the same with **P** (flat hand) and **S** (two fingers). Your gestures are saved in `gestures.json` for next time.
2. Press **Space**. "Rock… paper… scissors… shoot!" Throw your gesture before "shoot". The AI has already committed to its move.
3. After each round you see what it expected you to play. Try to be unpredictable, and watch the AI's win rate at the bottom.

| Key | Action |
| --- | --- |
| Space | Play a round |
| R / P / S | Record that gesture again (camera mode), or throw it (demo mode) |
| Q / Esc | Quit |

## How it works

**Pose features** (`features.py`). Raw landmark coordinates depend on where your hand is, how close it is and how it's tilted. Each hand is normalised first: centred on the wrist, scaled so the palm is length 1, rotated so the palm points up, and left hands mirrored to look like right hands. Then come the 42 coordinates, how far each fingertip reaches from the wrist, and the gaps between neighbouring fingertips. The tests check that moving, scaling, tilting or mirroring a hand leaves the features unchanged.

**k-NN.** To classify a new pose, find the 5 recorded poses closest to it and take a vote weighted by 1/distance. There's no training step, so recording a gesture again takes effect immediately. A throw only counts if the vote is above 60% for most of the last 8 frames.

**The opponent.** Three tables: what you threw after your last 1, 2 or 3 rounds (your move *and* its move, so it can learn "after losing with rock, they switch to paper"). Each table makes a prediction every round. Its score rises when it's right and falls when it's wrong, decaying over time. The most trusted prediction wins, and the AI plays its counter. 5% of the time it plays randomly, so it can't be read in return.

## Results (simulated, `python benchmark.py`)

**Gesture reader**: 6 gestures on a simulated hand with sloppy finger curls, tracker noise, random tilt, size, position and either hand:

| Examples per gesture | Accuracy |
| --- | --- |
| 1 | 84% |
| 3 | 88% |
| 10 | 94% |
| 30 | 94% |

**Opponent**: 200 rounds against simulated players with different habits, averaged over 50 matches:

| Player's habit | AI wins | Player wins | Draws |
| --- | --- | --- | --- |
| truly random | 33% | 32% | 35% |
| favours rock (50% of the time) | 60% | 20% | 20% |
| cycles rock → paper → scissors | 94% | 3% | 3% |
| repeats a move after winning | 48% | 25% | 27% |
| switches to what just beat them | 87% | 6% | 7% |

Against true randomness nobody can win, and the AI is right at the expected 33%. Against any habit, even a mild preference for rock, it pulls ahead. The order-2 and order-3 tables catch "win-stay, lose-shift" patterns that many people really do follow.

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

The tests check that features ignore position, size, tilt and handedness, that the reader recognises simulated gestures and saves and loads them, the game rules, that the opponent exploits a cycling player, and that it can't beat a random player by more than chance.
