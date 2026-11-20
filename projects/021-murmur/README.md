# Day 021 — Murmur

A hawk dives into a flock. Does the flock stick together or scatter? Starlings, sardines and wildebeest have all settled on an answer. Here, evolution has to find it.

Every bird follows five simple urges: move towards the middle of nearby birds (**cohesion**), match their heading (**alignment**), don't crowd (**separation**), get away from the hawk if you can see it (**flee**), and a little **wander**. How strongly each bird feels each urge, plus how far it can see, makes six numbers. A **genetic algorithm** tunes those six numbers so that as many birds as possible survive the hawk.

![The evolved flock in a tight ball, 148 of 150 birds alive, with the hawk (red) and its sight range](assets/preview.png)

## Run it

Python 3.11 or newer. Tested on Windows 11 with Python 3.14.5.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m murmur
```

After setup, Windows users can also double-click `run.cmd`.

## Try these first

1. Watch the **evolved** flock (it starts selected). When the hawk gets close, the ball splits and flows round it, then closes up again.
2. Press **2** for classic boids, which flock beautifully but ignore the hawk. Count the catches.
3. Press **H** to be the hawk, steering with the mouse. Try to catch a bird from the evolved flock.

| Key | Action |
| --- | --- |
| 1 / 2 / 3 / 4 | Solo runners / classic boids / hand-tuned + flee / evolved |
| R | New hunt |
| H | Be the hawk (it follows your mouse) |

## How it works

**The flock** (`flock.py`) is Craig Reynolds' *boids* (1987), vectorised so all birds update in one set of NumPy operations. Each bird only sees birds within its view radius. It adds up its five urges, weighted by its genome, steers a quarter of the way towards that direction and flies at constant speed. The world wraps at the edges.

**The hawk** is 50% faster than the birds. It chases whichever bird is nearest, catches it if it gets within 10 px, then has to circle away for a moment before attacking again.

**Evolution.** 12 flocks per generation. Each is scored on the fraction of 80 birds alive after 800 steps, averaged over 3 hunts with new starting positions every generation, so a flock can't win by luck. The top quarter breed: each child's genes are a random blend of two parents, plus noise. The two best survive unchanged. That's 10 generations, about 8 minutes on a laptop.

## Results

Survival on 10 hunts that were never used during evolution (`python benchmark.py`):

| Rules | Survival | Cohesion | Alignment | Separation | Flee | Wander | View |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Solo runners (no flocking) | 81% | 0 | 0 | 1.0 | 2.0 | 0.6 | 70 |
| Classic boids (ignores hawk) | 81% | 1.0 | 1.0 | 1.5 | 0 | 0.2 | 70 |
| Classic + flee, hand-tuned | 88% | 1.0 | 1.0 | 1.5 | 5.0 | 0.2 | 90 |
| **Evolved** | **94%** | 1.15 | 0.68 | 2.37 | 7.87 | 0.31 | 104 |

Evolution cut losses by half compared with my hand-tuned flock, and the genome shows how:
- **Flee almost at maximum, and see far.** Every bird reacts to the hawk from further away and more strongly.
- **Separation up, alignment down.** Birds keep more personal space and copy their neighbours less. When the hawk arrives, the flock can split into gaps instead of moving as one block that the hawk simply follows.
- **Cohesion stays about the same.** They still regroup, which matters: in a dense flock, the hawk keeps switching between targets that are all equally close.

### Which rules matter? Knock them out

`ablation.py` takes the evolved flock and removes one urge at a time, on the same 10 fresh hunts ([table](results/ablation.md)):

| Knocked out | Survival | Change |
| --- | ---: | ---: |
| nothing | 94.5% | |
| flee | 79.9% | **−14.6 pts** |
| alignment | 89.5% | −5.0 pts |
| cohesion | 89.6% | −4.9 pts |
| view back to 70 | 93.6% | −0.9 pts |
| wander | 94.0% | −0.5 pts |
| separation | 95.8% | **+1.3 pts** |

- **Fleeing is most of it**, as expected. Without it the evolved flock is no better than classic boids.
- **Flocking itself is worth about 5 points each for cohesion and alignment.** Birds that stay together and move together lose fewer to the hawk than the same birds acting alone.
- **Separation surprised me.** I read the evolved genome's high separation (2.37) as "keep gaps so the flock can split". The ablation says the opposite: with no separation at all, survival is slightly *higher*. Evolution only had 10 generations and noisy fitness, so it carried along a value that doesn't help. Reading meaning into every evolved number is a trap; knocking them out is the test.

### Against a faster hawk

Evolution only ever saw a hawk at 1.5× bird speed. `hawk_speed.py` makes it faster ([table](results/hawk_speed.md)):

| Hawk vs. birds | Hand-tuned + flee | Evolved | Evolved advantage |
| ---: | ---: | ---: | ---: |
| 1.25× | 93.5% | 95.2% | +1.8 pts |
| **1.5× (trained)** | 88.3% | 94.5% | **+6.2 pts** |
| 1.75× | 84.0% | 88.9% | +4.9 pts |
| 2× | 82.8% | 84.5% | +1.8 pts |
| 2.25× | 77.9% | 78.1% | +0.3 pts |

The evolved rules are specialists. Their edge is biggest against the hawk they were bred against and fades as it gets faster: at 2.25× bird speed no amount of clever flocking outruns it, and both flocks lose the same birds. To get rules that hold up, evolution would need to face a range of hawks, the same lesson as training Drift's cars on more than one track.

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

The tests check that distances wrap round the world the short way, that birds keep constant speed and stay in the world, that alignment makes headings agree, that the hawk catches a sitting bird, that fleeing improves survival, and that evolution returns a valid genome.
