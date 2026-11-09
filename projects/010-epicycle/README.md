# Day 010 — Epicycle

Draw any closed shape with the mouse and a chain of spinning circles redraws it. Each circle turns at a fixed speed and sits on the tip of the one before it. The last tip traces your drawing.

It's the **Fourier transform**, made visible. Any closed path, even a cat's head with sharp ears, can be written as a sum of circles turning at whole-number speeds. With a few circles you get a smooth blob. Add more and the corners come back.

![The same cat outline redrawn with 3, 8, 21 and 89 circles](assets/preview.png)

## Run it

Python 3.11 or newer. Tested on Windows 11 with Python 3.14.5.

From this folder:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m epicycle
```

After setup, Windows users can also double-click `run.cmd`. On macOS/Linux, use `.venv/bin/python` in place of `.venv\Scripts\python`.

## Try these first

1. Watch the built-in heart draw itself, then press **↓** a few times. With 3 circles, the heart turns into a lopsided egg.
2. Press **Tab** to try the star and the cat. Sharp corners need many more circles than smooth curves.
3. **Drag** to draw your own shape, such as your initial or a lightning bolt. Release the mouse and the circles take over.
4. Press **C** to hide the circles and watch only the pen.

| Key | Action |
| --- | --- |
| Drag | Draw a new shape |
| ↑ / ↓ | More / fewer circles (1 up to 512) |
| ← / → | Slower / faster |
| Tab | Next built-in shape (heart, star, maple, cat, infinity, square) |
| C | Show / hide the circles |
| S | Save the current drawing as an SVG in `exports/` (opens in any browser or vector editor) |
| Esc | Quit |

## How it works

1. **Resample.** Your mouse path has uneven gaps, so it is respaced into 512 points the same distance apart along the line (`fourier.resample`).
2. **Treat points as complex numbers.** A point (x, y) becomes z = x + iy. Moving around a circle is then just multiplying by e^(iθ).
3. **Discrete Fourier transform.** For every speed k, `fourier.dft` computes
   c_k = (1/N) Σ z_t · e^(−2πi·k·t/N).
   Each c_k is one circle: its length |c_k| is the radius and its angle is where the arm starts. Speeds above N/2 are treated as negative, so those circles spin clockwise.
4. **Sort by size.** The biggest circles carry the overall shape; tiny ones add corners and wiggles. Keeping only the largest *n* gives the best *n*-circle drawing.
5. **Chain them.** At time t, each circle's tip is the previous tip plus c_k · e^(2πi·k·t). The final tip is the pen.

The DFT is written out by hand rather than with `np.fft`, so the formula is visible. A test checks it matches `np.fft.fft` exactly.

## What I learned

- Corners are expensive. The cat needs about 20 circles to look right and 89 to get within a pixel, while the infinity sign is nearly perfect with 8.
- The error always goes down as circles are added, because each circle is chosen independently of the others (the sine waves are orthogonal).
- The panel also shows **energy kept**: the share of the shape's Σ|c_k|² held by the circles in use (Parseval's theorem says this equals the path's spread around its centre). The heart holds 98.6% with 4 circles and 99.75% with 8, yet the 4-circle drawing still looks clearly wrong: the last fraction of a percent is the dip and the point.
- All 512 circles redraw the 512 points exactly. The test checks the error is below 1e-8.

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

`make_preview.py` regenerates `assets/preview.png`.
