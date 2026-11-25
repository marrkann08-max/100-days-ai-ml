# Day 026 — Anomaly Watch

A camera watcher that learns what *normal* looks like and flags anything it can't explain, without ever being shown an example of a problem. Point it at a room for five seconds: daylight drifting, a flickering bulb, a lamp switching on and off. That's normal. Then walk in and stand still, and it lights up, with a heatmap of exactly where you are.

The model is **PCA** (principal component analysis), written out with an SVD. It learns the handful of ways normal frames vary, like "brighter or darker overall" or "lamp on or off". A new frame is rebuilt from those patterns alone, and whatever can't be rebuilt is the anomaly.

![A visitor standing still, the part of the frame PCA can't explain, and the three detectors' scores over time: only PCA clears its alarm line, and only while the visitor is there](assets/preview.png)

## Run it

Python 3.11 or newer and a webcam (or use `--demo`). Tested on Windows 11 with Python 3.14.5.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m watch            # webcam
.venv\Scripts\python -m watch --demo     # the synthetic room video
```

The first 150 frames (about 5 seconds) are learning time: keep the scene empty, and switch a light on and off if you want it to learn that too. Then walk into view. Press **L** to relearn, **Q** to quit.

## How it works

1. **Shrink.** Each frame becomes 40 × 30 greyscale, 1,200 numbers. That's plenty to see a person, and fast.
2. **Learn normal.** Stack the 150 learning frames, subtract their average and take the SVD. The top 8 right-singular vectors are the main ways normal frames differ: the "principal components". In the test video they explain 99.9% of all the variation.
3. **Score a new frame.** Subtract the average, project onto the 8 components, rebuild, and measure what's left over (root-mean-square residual). Lighting it has seen gets rebuilt almost perfectly. A person is a shape the components can't make, so it stays in the residual, which is also the heatmap.
4. **Threshold.** Alarm when the score is far above normal: median + 6 × the median absolute deviation of the learning frames' scores. That's robust, so one odd frame while learning doesn't wreck it.

Two simpler detectors are included for comparison:
- **frame difference**: how much changed since the last frame;
- **average background**: how far the frame is from the average normal frame.

## Results

A synthetic "security camera" video (`watch/scene.py`): 400 normal frames to learn from, then 500 frames with two visits, in which someone walks in from the door, stands still, then leaves. All the while the daylight drifts, the bulb flickers and the lamp switches on and off at random (`python benchmark.py`):

| Detector | Visitor frames caught | False alarms | AUC |
| --- | --- | --- | --- |
| frame difference | 0% | 0.0% | 0.48 |
| average background | 0% | 0.0% | 0.53 |
| **PCA (8 components)** | **100%** | **0.0%** | **1.00** |

- **Frame difference** only sees motion. Flicker and noise move every pixel a little all the time, so a threshold that ignores them also ignores a person, especially one standing still.
- **Average background** sees the person, but lighting changes move the whole frame more than a person does. Any threshold low enough to catch the visitor fires every time the lamp clicks or a cloud passes (AUC 0.53, basically chance).
- **PCA** explains lighting away and leaves the visitor, so a perfect separation is possible.

How many components does it need?

| PCA components | AUC | Caught | False alarms |
| --- | --- | --- | --- |
| 1 | 0.58 | 79% | 65.7% |
| 2 | 1.00 | 100% | 22.4% |
| 4 | 1.00 | 100% | 0.0% |
| 8 | 1.00 | 100% | 0.0% |

One component can model the daylight but not the lamp. Two can rank frames correctly but still raise false alarms. From 4 up, every normal variation is covered. The video is synthetic and clean. A real room has more kinds of normal (moving shadows, a TV, a pet), so it would need longer learning and more components, and it's honest to expect some false alarms.

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

The tests check the frame shrinking, that PCA explains variation it has seen but not something new, the two baseline detectors, that the threshold ignores outliers while learning, and that PCA catches a standing visitor with almost no false alarms.
