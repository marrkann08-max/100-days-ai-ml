# Day 029 — Four Zero

AlphaZero taught itself chess and Go with no human games, only the rules and self-play. Four Zero is the same recipe for Connect Four, small enough to train on a laptop CPU in about 15 minutes: a tree search guided by a neural network, which plays itself, learns from the games, and plays itself again.

You can play against any generation, from the untrained network to the strongest, and watch what it's thinking: its first instinct for each column, where its search went, and how it rates its chances.

![Playing against generation 6: the bars above the board are the network's instinct, and the panel shows where 200 simulations of search went and the AI's own estimate of its winning chances](assets/preview.png)

## Run it

Python 3.11 or newer, CPU is fine. Tested on Windows 11 with Python 3.14.5.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m fourzero
```

All 13 trained generations are in `models/` (180 KB each). `python train.py` retrains them from scratch (about 15 minutes) and `python arena.py` reruns the tournament (about 10 minutes on 4 cores). After setup, Windows users can also double-click `run.cmd`.

| Key | Action |
| --- | --- |
| Click | Drop a disc in that column |
| N | New game |
| S | Swap who moves first |
| [ and ] | Play an older or newer generation |

## How it works

**The network** is a small residual CNN with two heads. It sees the board as two 6×7 planes, *my discs* and *their discs*, always from the side of the player to move, so one network plays both colours. The **policy head** gives a probability for each of the 7 columns ("which moves look promising"), and the **value head** a number from −1 to +1 ("how good is this position for me").

**The search** (PUCT) runs simulations down a game tree. At each node it picks the column with the best balance of *what has worked so far* (Q) and *what the network suggests and hasn't been tried much* (P / (1 + N)). At a new position it doesn't play random moves to the end, as classic Monte Carlo tree search does: it asks the network for the value. After the simulations, the visit counts are a better policy than the network's raw guess.

**Self-play** is where the learning happens. Each generation plays 50 games against itself. For every position it records the board, the search's visit counts and, once the game ends, who won. Then the network trains on those examples, mirror images included: the policy head learns to predict where the search went, and the value head learns to predict the winner. Dirichlet noise at the root and sampled moves in the first 10 plies keep the games varied. The improved network makes the next generation's search better, and so on.

**The opponents** have no learning at all: *random*; *greedy*, which wins if it can, blocks if it must, never hands over a win, and otherwise prefers the centre; and classic **MCTS** with 200 or 1,000 random playouts per move.

## Results

Twelve generations, 600 self-play games and about 11,000 positions in total ([training log](results/training.json)). Each generation then played 16 games against each opponent, searching 200 simulations a move, alternating who moved first ([arena](results/arena.md); score = wins + half the draws):

![Score against greedy, MCTS 200 and MCTS 1000 by self-play generation](assets/progress.png)

| Generation | vs greedy | vs MCTS 200 | vs MCTS 1000 |
| ---: | ---: | ---: | ---: |
| 0 (untrained) | 0.25 | 0.19 | 0.06 |
| 3 | 0.53 | 0.34 | 0.12 |
| **6** | **0.69** | **0.38** | 0.12 |
| 9 | 0.66 | 0.22 | 0.12 |
| 12 | 0.28 | 0.31 | 0.16 |

- **It learns from nothing.** The untrained network wins a quarter of its games against greedy; three generations later it wins half, and by generation 6 more than two thirds. In the training log, every generation from 2 on beats a random player 95–100% of the time.
- **Then it drifts.** Generation 12 is back near where it started against greedy. That's a known failure of the simplest form of self-play: each new network replaces the old one even if it plays worse, and with only 50 games per generation, one bad batch can teach it bad habits. AlphaZero's predecessor, AlphaGo Zero, guarded against this with a **gate**: a new network only took over if it beat the current one in a match. That's the clear next step here, and it's why the app opens against generation 6, the best in the tournament, rather than the newest.
- **It never catches up with MCTS 1000** at 200 simulations a move, so 15 minutes of self-play isn't enough to beat an opponent that plays out 1,000 random games per move.

### Instinct or search?

How much of the strength is the network, and how much is the search on top of it? The final network against MCTS with 1,000 playouts:

| Simulations per move | Score vs MCTS 1000 |
| ---: | ---: |
| 0 (network alone) | 0.00 |
| 10 | 0.00 |
| 40 | 0.00 |
| 200 | 0.16 |
| 800 | 0.44 |

- **On its own the network loses every game**, and so it does with 10 or 40 simulations. Its instinct isn't yet good enough to avoid the tactical traps a deep search finds.
- **With 800 simulations it comes close to even** (0.44), using far fewer simulations than its opponent's 1,000 and no random playouts at all. The network's value estimate is doing real work: it replaces whole random games with one guess, and the guesses are good enough to steer a search.
- Generation 6 told the same story against greedy: 0.08 with 40 simulations, 0.67 with 200 (12 games each).

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

25 tests: the rules (all four directions of winning, full columns, draws, no moves after a win), the greedy player (takes wins, blocks, never hands over a win), both searches (find a win in one and a block even with a network that knows nothing), the network's masked prior, consistent self-play examples (value targets alternate sign from the winner's side, mirror images flip board and policy together), and that training lowers the loss.
