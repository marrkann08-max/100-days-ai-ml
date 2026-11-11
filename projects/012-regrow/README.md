# Day 012 — Regrow

One living cell sits in the middle of an empty grid. Every cell runs the same tiny neural network, and each one only sees its 8 neighbours. Nothing tells a cell where it is or what the picture should be. Yet together they grow a flower, stem and leaf included, and if you cut a hole in it, they grow it back.

This is a **neural cellular automaton**, after Mordvintsev et al.'s *Growing Neural Cellular Automata* (Distill, 2020). It's a small model of how an embryo grows from one cell, or how a lizard regrows its tail: a local rule in every cell that adds up to a global shape.

![From one cell to a flower; then a hole is cut and healed, and the right half is cut off](assets/preview.png)

## Run it

Python 3.11 or newer. Tested on Windows 11 with Python 3.14.5 (CPU only, no GPU needed).

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m regrow
```

A trained flower (`models/flower.pt`, 16 KB) is included. After setup, Windows users can also double-click `run.cmd`.

## Try these first

1. Press **R** and watch the flower grow from a single cell in about 40 steps.
2. **Drag** through the middle of the petals to cut cells away. Let go and they grow back.
3. Press **H** to cut off the whole right half. Healing works, but not perfectly; see below.
4. **Right-click** somewhere empty to plant a second seed and see what grows.

| Key | Action |
| --- | --- |
| Drag | Cut cells away (all channels set to zero) |
| Right-click | Plant a new live cell |
| H | Cut off the right half |
| R | Start again from one cell |
| [ / ] | Brush size |
| ↑ / ↓ | Faster / slower |
| Space | Pause |
| V | Cycle through the 8 hidden channels: the private signals cells pass to their neighbours (orange positive, blue negative) |

## How it works

**The cells.** Each cell holds 12 numbers: red, green, blue, alpha ("am I alive?") and 8 hidden values the network can use however it likes. They behave a bit like chemical signals between cells.

**One step, in every cell at once:**
1. **Perceive.** Look at itself and its neighbours through three fixed 3×3 filters: identity, and the Sobel gradients in x and y. That's 36 numbers.
2. **Think.** Run them through the same small network: 36 → 64 (ReLU) → 12. The output is a *change* to the cell's 12 values. The last layer starts at zero, so an untrained automaton does nothing.
3. **Fire randomly.** Each cell applies its change with probability 0.5. Real cells aren't synchronised, and this stops the rule depending on a global clock.
4. **Live or die.** A cell with no neighbour whose alpha is above 0.1 is cleared.

Only the network's ~3,000 weights are learned, by backpropagating through 40–60 steps of growth.

**Training** (`python -m regrow.train flower`). The trick from the paper is a **sample pool**: 256 grids are kept between batches, so the network also learns to *hold* the finished flower for a long time, not just to reach it once. Each batch of 8 takes grids from the pool:
- the worst one is reset to a single seed, so it keeps learning to grow from scratch;
- the 3 best get a random hole cut in them, so it learns to repair;
- after 40–60 steps, the results go back into the pool.

1,500 iterations take about 10 minutes on a laptop CPU.

## Results

Error is the mean squared difference from the target picture (`python make_figures.py`):

| Moment | Error |
| --- | --- |
| fully grown (step 149) | 0.0029 |
| right after a hole is cut (150) | 0.0659 |
| 50 steps later (200) | **0.0062**, healed |
| right after cutting off the right half (300) | 0.0496 |
| 120 steps later (420) | 0.0212, regrown but lopsided |
| long after (1000) | 0.0253 |

**A hole heals almost perfectly within 50 steps.** That's the kind of damage it practised in training. **Losing half the flower** is harder: the missing side regrows, but uneven, and the shape drifts slowly over hundreds of steps. It was trained on holes up to 6 cells across, never on losing half its body, and with short training (1,500 iterations, vs. 8,000 in the paper) it hasn't learned a fully stable shape. Longer training and bigger damage during training are the obvious next steps.

### What the hidden channels look like

Press **V** while it grows. Nobody told the network what to put in its 8 hidden channels, but in the trained flower several of them settle into position signals: smooth gradients that peak where the stem meets the flower, rings that trace the edge of the petals, and a separate signal along the stem and leaf. These are how a cell that only sees its 8 neighbours "knows" whether it should be a yellow centre or a pink petal. Cut a hole and you can watch the gradients flow back in before the colour does.

### How big a wound can it heal?

`damage_sweep.py` grows the flower, cuts a hole of radius *r* at its centre, gives it 150 steps, and repeats each size over 8 runs ([full table](results/damage_sweep.md)):

| Hole radius (grid is 32) | Error after the cut | Error after healing | Runs healed |
| ---: | ---: | ---: | ---: |
| 0 (no cut) | 0.0040 | 0.0044 | 8/8 |
| 4 | 0.0291 | 0.0055 | 8/8 |
| 6 | 0.0517 | 0.0113 | 3/8 |
| 8 | 0.0754 | 0.0420 | 0/8 |
| 12 | 0.1042 | 0.1041 | 0/8 |

Small wounds heal completely. Around radius 6 healing becomes a coin flip, and past 8 the survivors regrow something flower-ish but wrong. At 12 the hole takes every live cell, and with nothing alive there is nothing left to regrow from: the "alive" rule means life only spreads from life.

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

The tests check that an untrained automaton does nothing, that cells far from life stay dead, that damage clears every channel, that targets are valid premultiplied RGBA, and that a short training run reduces the loss. With the trained model present, they also check that it grows the flower and heals a hole.
