# Day 017 — Bandit Lab

A news site has six headlines and one slot on the front page. Each headline has a hidden click rate. Show the best one and you get the most clicks, but you only find out which is best by showing them. Every visitor spent testing a weak headline is a click lost.

That's the **multi-armed bandit** problem, the maths behind A/B testing, ad selection and recommendations. Bandit Lab runs five strategies side by side on the same headlines and shows what each one believes, where it spends its visitors, and how many clicks it loses.

![After 1,500 visitors: Thompson's beliefs narrowing around the true rates, regret curves, and where each strategy sent its visitors](assets/preview.png)

## Run it

Python 3.11 or newer. Tested on Windows 11 with Python 3.14.5.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m bandit
```

After setup, Windows users can also double-click `run.cmd`.

## Try these first

1. Watch the belief curves on the left. Each starts flat ("could be anything") and narrows around its dashed true rate. Headlines that clearly lose stay wide, because Thompson stops spending visitors on them.
2. Press **S**: the worst headline suddenly goes viral at 30%. See who notices. Most strategies are confident by now and keep showing the old favourite for a long time.
3. Press **D** to turn on drift (click rates wander slowly over time) and **R** to restart. The forgetting variant of Thompson sampling is built for this.

| Key | Action |
| --- | --- |
| ↑ / ↓ | Faster / slower |
| Space | Pause |
| R | Restart with the same headlines |
| N | New headlines |
| D | Drift on / off |
| S | The worst headline goes viral |

## The strategies

| Strategy | Idea |
| --- | --- |
| **Random** | Show a random headline. The baseline. |
| **ε-greedy** | Show the best so far; 10% of the time, a random one. |
| **UCB1** | Optimism: score each headline by its estimate *plus* an uncertainty bonus, √(2 ln t / n), and show the top score. Rarely shown headlines get a big bonus. |
| **Thompson sampling** | Keep a Beta(1 + clicks, 1 + misses) belief per headline. For each visitor, draw one plausible rate from each belief and show the winner. Uncertain headlines sometimes draw high and get tried; clear losers almost never do. |
| **Thompson, forgetting** | The same, but every belief slowly decays back towards the prior (×0.999 per visitor), so old evidence fades and it keeps noticing change. |

## Results

Average clicks lost compared with always showing the best headline: 200 simulated sites, 6 headlines with click rates of 2–15% (`python benchmark.py`):

| Strategy | Fixed rates: after 1,000 | after 5,000 | Drifting rates: after 1,000 | after 5,000 |
| --- | --- | --- | --- | --- |
| Random | 46.6 | 232.9 | 98.8 | 851.9 |
| ε-greedy | **22.3** | 64.7 | 51.7 | 394.0 |
| UCB1 | 38.7 | 156.3 | 62.3 | 185.7 |
| Thompson | 23.4 | **51.2** | **40.0** | 310.5 |
| Thompson, forgetting | 26.0 | 98.9 | 43.1 | **181.6** |

![Average regret curves for fixed and drifting click rates](results/regret.png)

- **When rates are fixed, Thompson sampling wins.** Its regret curve bends flat: once it's sure, it barely wastes visitors. ε-greedy starts well but keeps paying its 10% exploration tax forever.
- **UCB1 is too cautious here.** Its uncertainty bonus is tuned for worst cases, and with click rates this low it keeps re-checking headlines it should have dropped. **UCB1-Tuned** (`bandit.strategies.UCB1Tuned`) sizes the bonus by each headline's actual variance, p(1 − p), and halves UCB1's regret with fixed rates (79.7 vs. 158.1 clicks lost after 5,000 visitors, 100 sites). Thompson is still better (51.7). With drifting rates the smaller bonus backfires a little (219 vs. 190), because a confident estimate is slower to notice change.
- **When rates drift, plain Thompson gets stuck.** After thousands of visitors its beliefs are so confident that it doesn't notice the best headline has changed. Forgetting fixes that and wins by the end, at the cost of some regret when nothing changes. Choosing the strategy means deciding how much you expect the world to change.

### How fast should it forget?

The forgetting sampler multiplies its evidence by a discount every visitor. `forgetting.py` sweeps it ([table](results/forgetting.md)):

| Discount | Remembers about | Fixed rates | Drifting rates |
| ---: | ---: | ---: | ---: |
| 0.99 | 100 visitors | 189.7 | 415.2 |
| 0.995 | 200 | 164.9 | 311.8 |
| **0.999** | **1,000** | 100.1 | **175.7** |
| 0.9995 | 2,000 | 79.1 | 189.7 |
| 0.9999 | 10,000 | 58.8 | 270.4 |
| 1 (never) | forever | **51.7** | 318.7 |

Forgetting too fast is as bad as never forgetting: with a 100-visitor memory, a headline with a 5% click rate gets about 5 clicks of evidence, which is not enough to tell it from its neighbours. The best memory for drifting rates (about 1,000 visitors) is the one the app uses; in a world that never changes, every bit of forgetting costs something.

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

The tests check the Beta update and the forgetting, that UCB1 tries every arm first, that greedy exploits the best estimate, that simulated clicks match their rates, that drift stays in range, that learning beats random, and that Thompson's regret grows more slowly over time.
