# Day 011 — Inkwell

Paint a few drops of ink into a dish and watch them grow into coral, fingerprints, leopard spots or cells that keep dividing. Two chemicals spread and react, and two numbers decide which pattern you get. Then drop in a **photo** of a texture and Inkwell searches for the chemistry that grows it.

The chemistry is the **Gray–Scott reaction–diffusion model**, the same kind of process Alan Turing proposed for animal markings. The search is the AI part: an **evolution strategy** proposes recipes, and a **convolutional network with random weights** (no training, no downloads) judges how close each grown texture is to the photo.

![Six recipes grown from the same random drops](assets/preview.png)

## Run it

Python 3.11 or newer. Tested on Windows 11 with Python 3.14.5.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m inkwell
```

After setup, Windows users can also double-click `run.cmd`. To match a texture from the command line:

```powershell
.venv\Scripts\python -m inkwell.search my_texture.jpg
```

## Try these first

1. Hold the left mouse button and paint. Press **1–6** to switch recipes while it grows: the same ink becomes coral, then splits into cells.
2. Press **2** (mitosis) and watch single spots grow and divide in two, over and over.
3. Press **P** to cycle colour palettes and **R** to scatter random drops.
4. **Drop a photo** of a texture onto the window, such as zebra stripes, a leopard, a fingerprint or a coral close-up. The panel shows the search running; after about a minute the dish switches to the chemistry it found.

| Key | Action |
| --- | --- |
| Left drag / right drag | Paint ink / erase |
| 1–6 | Coral, mitosis, maze, holes, spots, worms |
| Drop an image | Search for the chemistry that grows it |
| P | Next palette |
| R / C | Random drops / clear the dish |
| ↑ / ↓ | More / fewer steps per frame |
| Space | Pause |
| S | Save the dish to `exports/`, plus a 2 × 2 tiled copy: the dish wraps at its edges, so every pattern tiles seamlessly as a wallpaper or texture |

## How it works

### The chemistry

The dish holds two chemicals, U and V, on a 256 × 256 grid that wraps at the edges. Each step:

```
U += 0.16·∇²U − U·V² + F·(1 − U)
V += 0.08·∇²V + U·V² − (F + k)·V
```

- **∇²** (the Laplacian) spreads each chemical to its neighbours. U spreads twice as fast as V.
- **U·V²**: V turns U into more V. It feeds itself, but only where there's enough of both.
- **F** feeds fresh U in from outside, and **F + k** removes V.

Change F and k slightly and the pattern changes completely. All six recipes use the same equations.

### The texture judge

To compare a grown pattern with a photo, Inkwell needs a measure of "same texture" that doesn't care *where* the spots are. It uses the Gram-matrix idea from neural style transfer (Gatys et al.):

1. Run the image through a small CNN: 5×5 conv (24 filters) → ReLU → pool → 5×5 conv (32 filters) → ReLU.
2. For each layer, compute how strongly each pair of filters fires together across the whole image (the **Gram matrix**). That captures *what kinds* of edges and blobs appear, not *where*.
3. Add the image's power spectrum, which tells spot size and stripe spacing.

The filters are **random and never trained**. Ustyuzhaninov et al. showed random filters capture texture surprisingly well, so the judge needs no dataset and no download. The convolutions are done with FFTs in plain NumPy.

### The search

A **cross-entropy method**, a simple evolution strategy over (F, k):
1. sample 16 recipes from a Gaussian,
2. grow all 16 at once as one NumPy array and score each one,
3. refit the Gaussian to the best 4 and repeat for 10 generations.

Photos have an unknown scale and polarity (dark spots on light or the reverse), so each candidate is compared with the photo at three zoom levels and both polarities, and the closest match counts.

## Results: can it recover a hidden recipe?

Each built-in recipe was grown from one set of random drops, its F and k were hidden, and the search had to find them from the texture alone. It grows its candidates from *different* drops, so it can't match pixels (`python benchmark.py`):

| Recipe | True F / k | Found F / k | Error (% of search range) |
| --- | --- | --- | --- |
| coral | 0.0545 / 0.0620 | 0.0466 / 0.0617 | 8.8% / 1.0% |
| mitosis | 0.0367 / 0.0649 | 0.0215 / 0.0574 | 16.9% / 30.0% |
| maze | 0.0290 / 0.0570 | 0.0317 / 0.0580 | 3.0% / 3.9% |
| holes | 0.0390 / 0.0580 | 0.0413 / 0.0593 | 2.5% / 5.3% |
| spots | 0.0300 / 0.0625 | 0.0380 / 0.0579 | 8.9% / 18.4% |
| worms | 0.0460 / 0.0630 | 0.0446 / 0.0630 | 1.5% / 0.1% |

![Targets (top) and what the search grew (bottom)](results/benchmark.png)

Four of six land within about 5% of the truth. The two misses are informative. For **mitosis** the search found a *different* recipe that grows nearly the same scattered spots. Several (F, k) pairs give similar textures, so the texture alone can't always tell them apart. For **spots** it found a hexagonal hole pattern, the inverse of a spot grid, which the polarity check scores as close. A stricter judge would need to check polarity separately.

## Pattern readout

The panel counts separate patches of ink (cells above 0.2, joined up/down/left/right, wrapping round the edges) and the share of the dish they cover. After 5,000 steps from the same six drops on a 128 × 128 dish:

| Recipe | Patches | Ink coverage |
| :--- | ---: | ---: |
| coral | 3 | 52% |
| mitosis | 70 | 17% |
| maze | 5 | 43% |
| holes | 1 | 72% |
| spots | 103 | 22% |
| worms | 7 | 37% |

Two numbers are enough to tell the families apart: spot recipes make many small patches, while maze, coral and holes make a few large connected ones.

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

The tests check the Laplacian, that an empty dish stays empty, that drops wrap round the edges, that mitosis spots divide and coral spreads, that the texture fingerprint ignores position and tells recipes apart, and that the search stays within bounds and improves.
