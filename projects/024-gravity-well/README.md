# Day 024 — Gravity Well

Three stars of equal mass, pulling on each other. Almost any way you start them, the dance falls apart within a few orbits: one gets flung out and the other two pair off. The three-body problem has no general solution. But a few special starting conditions make the motion repeat *forever*, and the most famous is the **figure-eight**: three bodies chasing each other round one ∞-shaped track. It was found numerically in 1993 by Cris Moore, and proven to exist by Chenciner and Montgomery in 2000.

Gravity Well is a gravity sandbox and an **optimisation search** that hunts for periodic orbits without being told any. It found the figure-eight from four random starts, every time.

![The orbit the search found: three equal masses on one figure-eight, shown at quarter-periods](assets/preview.png)

## Run it

Python 3.11 or newer. Tested on Windows 11 with Python 3.14.5.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m gravity
```

After setup, Windows users can also double-click `run.cmd`. `python discover.py` reruns the search (about 15 minutes).

| Key | Action |
| --- | --- |
| 8 | The discovered three-body figure-eight |
| S | Sandbox: one heavy sun |
| Drag | Launch a planet (drag length and direction = velocity) |
| K | Kick every body slightly, to test stability |
| C | Clear trails |
| ↑ / ↓ | Faster / slower |

## How it works

**Physics** (`physics.py`). Newton's gravity with G = 1, integrated with **velocity Verlet** (leapfrog): half a velocity step, a full position step, half a velocity step. Unlike simple Euler steps, it's *symplectic*: its energy error wobbles but doesn't build up, so orbits don't slowly spiral in or out. The panel shows the energy drift live.

**Making the search small.** Many known orbits, including the figure-eight, pass through a moment where all three bodies are in a line with one in the middle. So the search starts there:

- bodies 1 and 2 at (−x, 0) and (+x, 0), body 3 at the origin;
- bodies 1 and 2 moving with (vx, vy), body 3 with (−2vx, −2vy), so total momentum is zero.

That leaves four unknowns: x, vx, vy and the period T.

**Score.** Simulate for 1.5 T and find the moment, after T/2, when the system comes closest to its starting state (positions *and* velocities). The distance at that moment is the score; 0 means the motion repeats exactly.

**Search.**
1. A **cross-entropy method**: sample 40 candidates, keep the best 8, refit the sampling distribution, 12 rounds.
2. **Nelder–Mead** (SciPy) to polish from about 10⁻³ down to 10⁻¹¹.

## Results

Four independent searches from random starts (`results/benchmark.md`):

| x | vx | vy | Period T | Return error | T / x^1.5 | Survives a 10⁻⁴ kick for |
| --- | --- | --- | --- | --- | --- | --- |
| 0.884 | 0.369 | 0.567 | 5.26 | 1.0 × 10⁻¹¹ | 6.326 | 10+ periods |
| 0.991 | 0.341 | 0.538 | 6.21 | 4.2 × 10⁻¹⁰ | 6.291 | 10+ periods |
| 1.007 | 0.338 | 0.534 | 6.36 | 4.7 × 10⁻¹⁰ | 6.291 | 10+ periods |
| 1.202 | 0.317 | 0.486 | 8.34 | 5.9 × 10⁻¹⁰ | 6.326 | 10+ periods |

At first these look like four different orbits. They're **one orbit at four sizes**. Gravity has a scaling law (Kepler's third law): make an orbit *x* times bigger and its period grows by *x*^1.5. Dividing each period by *x*^1.5 gives 6.29–6.33 every time; the small spread comes from measuring the period on a 0.01 time grid. That matches the published figure-eight, whose period at unit size is 6.3259. The search rediscovered it and the scaling law together.

It's also **stable**: nudged by 10⁻⁴, every copy stays on track for the full 10 periods tested. Press **K** in the app to give it a bigger shove and watch it wobble but hold, up to a point.

**Limitation:** the symmetric starting line limits what the search can find. Hundreds of other periodic three-body orbits are known (Šuvakov and Dmitrašinović found 13 new families in 2013), and most need unequal speeds or no symmetry at all, which means a bigger search space.

### Why leapfrog?

`integrators.py` runs the figure-eight for 50 periods with three ways of stepping time ([table](results/integrators.md)):

| Method | Force evaluations per step | dt | Worst energy error | Energy error at the end | Bodies' drift from start |
| --- | ---: | ---: | ---: | ---: | ---: |
| Euler | 1 | 0.002 | 57% | 57% | 1.74 |
| **Leapfrog** (app) | 2 | 0.002 | 3.4 × 10⁻⁶ | **8 × 10⁻¹⁴** | 0.000 |
| RK4 | 4 | 0.002 | 1.1 × 10⁻¹⁰ | 1.1 × 10⁻¹⁰ | 0.001 |
| Euler | 1 | 0.01 | 690% | 690% | 305 |
| **Leapfrog** (app) | 2 | 0.01 | 8.5 × 10⁻⁵ | 1.2 × 10⁻⁷ | 0.022 |
| RK4 | 4 | 0.01 | 3.3 × 10⁻⁷ | 3.3 × 10⁻⁷ | 0.001 |

- **Euler is useless here.** It adds energy every step, and the three bodies fly apart.
- **RK4 is more accurate per step, but its error only grows.** Its worst error and its final error are the same number: energy leaks steadily in one direction.
- **Leapfrog's error wobbles and comes back.** It is *symplectic*: it exactly conserves a slightly different energy, so the error swings during each orbit and returns to almost nothing (10⁻¹⁴) after a whole period. Over very long runs that bounded wobble beats a slow, steady leak, and it costs half the force evaluations of RK4. That's why every planetary simulator, and this app, uses it.

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

The tests check Newton's third law, the period of a circular orbit (2π), energy conservation over two figure-eight orbits, that the published figure-eight returns to its start, zero total momentum in search starting states, and that the published orbit, rotated and scaled into the search's coordinates, scores as periodic.
