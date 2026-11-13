# Day 014 — Q-Maze

An agent drops into a maze it has never seen. It doesn't know where the exit is, what walls are or that lava hurts. It starts by stumbling around at random, and a few hundred attempts later it walks the shortest route without hesitating.

That's **Q-learning**, and the window shows what the agent has learned as it goes. Each square is coloured by how valuable the agent thinks it is, and the arrows show the move it would make there. You can watch the value spread backwards from the exit one square at a time, like water finding its way downhill.

![The agent after 150 episodes: values glow towards the exit and the arrows trace the 40-step shortest path](assets/preview.png)

## Run it

Python 3.11 or newer. Tested on Windows 11 with Python 3.14.5.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m qmaze
```

After setup, Windows users can also double-click `run.cmd`.

## Try these first

1. Leave it running at the default speed. The first episodes take hundreds of steps; watch the chart drop as the gold trail reaches the start.
2. When **best known** turns green and matches **shortest**, click a wall cell on the agent's route to open a shortcut, or click a floor cell to block the route. The agent starts exploring again and finds the new best way.
3. **Right-click** a cell on the route to drop lava in its path. It learns to go around.
4. Press **N** for a new maze and **↑** a few times to watch it learn in seconds.

| Key | Action |
| --- | --- |
| ↑ / ↓ | Faster / slower (1 to 2000 steps per frame) |
| Space | Pause |
| N | New maze |
| R | Forget everything (reset the Q-table) |
| E | Explore again (set epsilon to 0.5) |
| A / V | Show / hide arrows and values |
| Click / right-click | Add or remove a wall / lava |

## How it works

The agent keeps a table **Q[square, move]**: the total reward it expects if it makes that move there and plays well afterwards. Rewards are:

| Event | Reward |
| --- | --- |
| Each step | −1 (so shorter routes are better) |
| Bumping a wall | −5 |
| Lava | −100, episode over |
| Exit | +100, episode over |

After every single move it updates one entry:

```
Q[s, a] ← Q[s, a] + α · (reward + γ · max Q[s', ·] − Q[s, a])
```

with α = 0.5 (how far to move towards the new estimate) and γ = 0.95 (how much it cares about the future). The `max Q[s', ·]` term is the key idea: a square's value comes from the best square next to it. Once the exit has been found once, its value leaks backwards along the route, one square per visit.

It explores with **epsilon-greedy**: a random move with probability ε, otherwise the best move it knows. ε starts at 1 (pure random) and shrinks by 3% after each episode, down to 2%.

Mazes are carved with a randomised depth-first search, then about 8% of the inner walls are knocked out so there are loops and more than one way through. Lava goes on side paths only, so the maze always stays solvable. Breadth-first search gives the true shortest path to compare with.

## What I learned

- The value map is the most useful view. Without it, Q-learning looks like random wandering until it suddenly works. With it, you can see the knowledge spreading backwards from the exit.
- The wall penalty matters. With only the step penalty, the agent wastes many early moves walking into walls, because they cost the same as moving.
- Changing the maze after it has converged shows the weakness of a pure table: ε is already tiny, so it barely explores. That's why changing a cell bumps ε back up.

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

The tests check the Bellman update by hand, that walls block and cost, that the agent learns the true shortest path (compared with BFS) and avoids lava, and that mazes are bordered, solvable and repeatable.
