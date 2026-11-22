# Day 023 — Lenia

The Game of Life, but smooth. Instead of cells that are on or off, every cell holds a value from 0 to 1, looks at a soft ring of neighbours instead of the 8 around it, and changes a little at a time. With the right settings, blobs appear that hold their shape and glide across the world like microscopic animals.

Finding those settings is the hard part: almost every combination dies out or floods the world. So Lenia here comes with an **evolutionary search** that discovers creatures on its own. It found six species of glider in about a minute, in the same region of settings where Lenia's best-known creature, *Orbium*, lives, without being told where to look.

![Three discovered creatures, each shown in four frames 40 steps apart as they glide (and wrap round the edge)](assets/preview.png)

## Run it

Python 3.11 or newer. Tested on Windows 11 with Python 3.14.5.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m lenia
```

Six discovered creatures are included in `creatures/`. Run `python discover.py` to search for new ones (about a minute). After setup, Windows users can also double-click `run.cmd`.

## Try these first

1. Watch creature 1 glide. Press **→** to see the others; each has its own rule.
2. **Click** to drop more copies (randomly rotated) and make two crash into each other. Sometimes they merge, sometimes both die, sometimes one survives.
3. **Right-click** to wipe out half of a creature. Small injuries heal; big ones kill it.
4. Press **R** for a random soup. Under a creature's rule, a few gliders often emerge from the noise by themselves.

| Key | Action |
| --- | --- |
| ← / → | Previous / next creature (each brings its own rule) |
| Click | Drop a copy of the creature |
| Right-click | Wipe an area |
| R / C | Random soup / clear |
| ↑ / ↓ | Faster / slower |
| Space | Pause |

## How it works

**Lenia** (Bert Chan, 2019). Each step:

```
U = K * A                                  how full is my neighbourhood?
A ← clip(A + dt · G(U), 0, 1)              grow if it's just right, shrink otherwise
G(U) = 2·exp(−(U − μ)² / 2σ²) − 1
```

- **K** is a soft ring (or several concentric rings with different heights) of radius 13, normalised to sum to 1. The convolution runs through FFTs, so a whole step takes about a millisecond.
- **μ** is the "just right" amount of neighbourhood, and **σ** is how picky cells are about it.

**The search** (`lenia/search.py`). A genome is a rule (μ, σ and 1–3 ring heights) plus a 20 × 20 starting blob. Each genome is run for 300 steps and judged:

| Fate | Test | Score |
| --- | --- | --- |
| died | mass falls to nothing | 0 |
| spread | covers over 6% of the world | 0 (that's a pattern, not a creature) |
| scattered | mass not concentrated in one body | 0 |
| still / glider | alive, compact | 1 + mass steadiness + distance travelled (capped) |

The top quarter of each generation are mutated (small changes to μ, σ, the ring heights and the blob) to make the next one, plus a few random newcomers. A "spread" rule was the first trap: the earliest version rewarded movement without checking compactness, and evolution happily produced world-filling patterns that "moved". The compactness tests fixed that.

## Results

200 random genomes, run for 300 steps each (`python discover.py`):

| Fate | Share |
| --- | --- |
| died | 58% |
| filled the world | 38% |
| compact, still | 2% |
| **compact glider** | **2%** |

Random search finds a glider once in about fifty tries. Evolution finds them in its first generation, then keeps improving them: 109 glider genomes over 12 generations, kept as 6 distinct species:

| Creature | μ | σ | Kernel rings | Mass | Travelled in 270 steps |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.164 | 0.0209 | 0.73, 0.97, 0.86 | 115 | 62 cells |
| 2 | 0.176 | 0.0205 | 0.65, 0.96, 0.82 | 117 | 59 cells |
| 3 | 0.183 | 0.0233 | 0.66, 0.89, 0.82 | 127 | 61 cells |
| 4 | 0.183 | 0.0257 | 0.82, 0.90, 0.92 | 131 | 51 cells |
| 5 | 0.174 | 0.0158 | 0.56, 0.88, 0.89 | 112 | 42 cells |
| 6 | 0.196 | 0.0212 | 0.66, 1.00, 0.93 | 126 | 39 cells |

All six sit in a narrow band (μ ≈ 0.16–0.20, σ ≈ 0.016–0.026) next to *Orbium* (μ = 0.15, σ = 0.015), and all use three-ring kernels. Gliders live on a thin edge between dying and exploding, and the search keeps converging on that edge.

### How fragile are they?

`stability.py` nudges each creature's μ and σ by up to ±12% and runs it again ([table](results/stability.md)):

![Fate of each creature as its rule is nudged](results/stability.png)

| Creature | Still a glider |
| --- | ---: |
| 1 | 49% |
| 2 | 78% |
| 3 | 63% |
| 4 | 37% |
| 5 | 51% |
| 6 | 90% |

- **The edge is a diagonal.** Lowering μ or raising σ makes growth easier, and past a line the creature spreads until it fills the world. The two parameters trade off against each other, so what matters is roughly their ratio, not either one alone.
- **Creature 6 is robust, creature 4 is fragile.** 6 survives almost every nudge; 4 sits right on the edge and spreads if μ drops even a few percent.
- **Creature 5 is chaotic.** Its map is speckled: tiny changes flip it between gliding and dying, with no clean boundary. It's alive, but only just, and only by luck of the exact numbers.

### When two creatures meet

`collide.py` sends two copies of each creature at each other on a 160 × 160 world, head-on and with sideways offsets, and checks what is left after 500 steps. A control runs each creature alone for the same time ([table](results/collisions.md)):

![Two copies after a head-on collision](results/collision.png)

| Creature | Alone | Head-on collision |
| --- | --- | --- |
| 1, 3, 4 | lives | **explodes** at every offset: the combined mass tips them over the edge into growth that fills the world |
| 2 | lives | **merges** into a single still body, a slowly turning flower, at every offset |
| 6 | lives | **annihilates** when they hit; at a 12-cell offset they graze and both carry on |
| 5 | **dies on its own** by step 500 | (so its collisions say nothing) |

The same rule decides how a creature behaves alone and in company, but you can't tell one from the other. The stability maps above explain part of it: 1, 3 and 4 sit close to the "spread" edge, so extra mass pushes them over; 6 has room on every side. Creature 5 dying alone was a surprise: the search only watched 300 steps, and it fades at about step 350. `lenia.search.lifetime()` now runs candidates for 1,500 steps before `discover.py` keeps them; the other five creatures all last at least 3,000 steps on both world sizes.

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

The tests check that kernels sum to 1, that growth peaks at μ, that an empty world stays empty, that values stay in [0, 1], that the centre of mass wraps round the edges, that mutations stay in range, the compactness measure, and that a saved creature really is a living glider.
