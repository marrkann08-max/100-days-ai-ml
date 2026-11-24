# Day 025 — Voronoi Glass

Turn any picture into a stained-glass window: hundreds of rounded pieces of coloured glass, each one the average colour of the patch it covers, held together by dark lead lines. The pieces are **Voronoi cells**: each piece is the region closer to its seed point than to any other. The seeds are arranged by **weighted Lloyd relaxation**, which is k-means clustering on pixel *positions*, so they spread into even, rounded shapes, with more of them where the picture is busy.

It also turned into a small lesson about the difference between *looking good* and *fitting well*.

![The bird, its detail map, 500 even pieces, and 500 pieces packed into the detailed areas](assets/preview.png)

## Run it

Python 3.11 or newer. Tested on Windows 11 with Python 3.14.5.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m glass my_photo.jpg glass.png --cells 900
.venv\Scripts\python -m glass --demo           # the three built-in scenes -> demo/
```

| Option | Default | What it does |
| --- | --- | --- |
| `--cells` | 800 | Number of glass pieces |
| `--lead` | 2 | Lead line width in pixels |
| `--uniform` | off | Even pieces everywhere, ignoring detail |
| `--max-size` | 900 | Shrink large photos to this many pixels across first |

Name the output `something.svg` to get **vector** glass: one polygon per piece, computed exactly from the Voronoi diagram of the final seeds (mirrored across the edges so border cells are cut cleanly). It stays sharp at any size, so it can be printed as a poster or sent to a vinyl or laser cutter.

## How it works

1. **Detail map.** Edge strength (Sobel filter), blurred, with a small floor so flat sky still gets some pieces.
2. **Seeds.** Scatter *n* points at random, with probability proportional to detail.
3. **Weighted Lloyd relaxation**, 10 rounds:
   - give every pixel to its nearest seed (a k-d tree makes this fast), which forms the Voronoi cells;
   - move each seed to the detail-weighted centre of its cell.

   This is exactly k-means on (x, y) positions, with every pixel weighted by its detail. The cells settle into even, rounded shapes that are smaller where the weight is high.
4. **Glass.** Each cell gets its average colour, slightly brighter towards its middle (light through glass), and lead lines go where neighbouring pixels belong to different cells.

## Results: does packing cells into detail make a better likeness?

Error is the mean colour difference (0–255) between the picture and each cell's flat average colour, over the whole image and over its busiest 10%, averaged over the three demo scenes (`python benchmark.py`):

| Cells | Even: whole | Detail-weighted: whole | Even: busiest 10% | Detail-weighted: busiest 10% |
| --- | --- | --- | --- | --- |
| 200 | **12.7** | 15.1 | 34.9 | 34.8 |
| 500 | **9.2** | 10.6 | **31.0** | 32.4 |
| 1000 | 7.1 | 7.2 | 27.5 | 27.3 |
| 2000 | 5.7 | **5.2** | 23.6 | **20.6** |

And more relaxation steps (600 weighted cells, bird scene):

| Lloyd iterations | 0 | 2 | 5 | 10 | 20 |
| --- | --- | --- | --- | --- | --- |
| Error | **10.4** | 10.4 | 11.1 | 11.7 | 12.2 |

Neither result is what I expected:
- **Packing cells into detail doesn't help until there are lots of them.** With few cells, the ones spent on outlines leave big, blotchy pieces elsewhere, and outlines still get crossed. Only around 2,000 cells do the small pieces start tracing edges properly and win, by 13% in the busiest areas.
- **Relaxation makes the glass prettier and the fit worse.** Lloyd's algorithm rounds cells into even, honeycomb-like shapes, which is what makes it look like real stained glass. But round cells don't follow the picture's edges, so the colour error goes *up* with every round.

Real glass artists cut pieces along the edges of the drawing. Doing that here would mean letting the image's edges, not just their density, steer cell boundaries, for example by clustering in (x, y, colour) space, as SLIC superpixels do. That's the obvious next step.

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

The tests check that detail peaks at an edge, that weighted seeds crowd the edge, that Lloyd relaxation splits a square into two equal cells, that cells matching the picture give an exact fill, and that the output is a valid image.
