# Day 020 — Palette Thief

Steal the colours of one picture and repaint another with them. Drop a sunset photo on the left and a forest on the right, and the forest comes back in dusk purples and gold, still with all its shading.

Under the hood it's **k-means clustering**, written from scratch with k-means++ starts. It runs in **CIELAB**, a colour space built so that equal distances *look* equally different. The colours of a sunset aren't six neat paint pots, so finding the six that best summarise it is a real clustering problem.

![Each row: a scene's palette, two other scenes repainted with it, and the scene posterised to its 6 colours. All scenes are drawn in code; no photos are included.](assets/preview.png)

## Run it

Python 3.11 or newer. Tested on Windows 11 with Python 3.14.5.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m palette
```

After setup, Windows users can also double-click `run.cmd`.

## Try these first

1. Drag a photo you like the colours of (a film still, a painting, a sunset) onto the **left** pane.
2. Drag a different photo onto the **middle** pane. The right pane shows it in the first photo's colours.
3. Press **↑ / ↓** to change how many colours are stolen. With 3 you get a poster; with 12 it's subtle.
4. Press **M** to switch between *colour transfer* (keeps shading) and *posterise* (every pixel snaps to a palette colour).

| Key | Action |
| --- | --- |
| Drop an image | Left half of the window: palette source. Right half: picture to repaint. |
| ↑ / ↓ | More / fewer colours (2–16) |
| M | Transfer / posterise |
| X | Swap the two pictures |
| Tab | Next pair of demo scenes |
| S | Save the result as `palette_thief.png` |

## How it works

1. **Sample** 6,000 random pixels. That's plenty to find the main colours, and it's fast.
2. **Convert to CIELAB** (`rgb_to_lab`, written out from the sRGB/D65 formulas). L is lightness, a is green↔red, b is blue↔yellow.
3. **k-means.** Start with *k* centres chosen by **k-means++**: the first at random, and each next one picked with probability proportional to its squared distance from the nearest centre so far, so the starts spread out over the colours. Then repeat: assign every pixel to its nearest centre, and move each centre to the mean of its pixels.
4. **Palette.** The centres, sorted by how many pixels they cover.
5. **Transfer.** Cluster the *target* picture into the same number of colours, then pair its clusters with the palette by lightness: darkest with darkest, brightest with brightest. Each pixel then moves by its cluster's offset in Lab, blended softly between its two nearest clusters. The colours change, but the texture and shading stay.

## Results

Repainting each scene with only its own *k* colours, then measuring how different it looks from the original (mean ΔE, where about 2.3 is the smallest difference most people notice; `python benchmark.py`):

| Colours | Clustered in RGB | Clustered in Lab |
| --- | --- | --- |
| 4 | 7.88 | **7.42** |
| 6 | 6.49 | **5.65** |
| 8 | 5.86 | **5.01** |
| 12 | 4.77 | **4.38** |

Clustering in Lab gives palettes that look 6–15% closer to the original at every size, for the same amount of work. The difference is biggest in the forest and neon scenes, where RGB wastes clusters on dark shades that look the same and merges greens that look different.

**k-means++ vs. random starts** (6 colours, 20 runs per scene, compared with the best result found):

| Start | Average | Worst |
| --- | --- | --- |
| random pixels | 1.27× the best | 1.72× the best |
| k-means++ | **1.10×** | **1.65×** |

k-means only finds a *local* best, so where it starts matters. Spreading the starts out with k-means++ cuts the average gap by almost two thirds.

**A limitation:** transfer moves every pixel by its cluster's offset, so noise moves with it. Going from a muted palette to a high-contrast one (the neon row) also exaggerates grain, which you can see in the preview.

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

The tests check the RGB↔Lab round trip and known Lab values for white, black and red, that k-means finds obvious clusters, that a two-colour image gives the right palette and shares, that more colours give less error, and that transfer keeps the image size and takes on the new palette.
