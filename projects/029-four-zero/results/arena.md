# Arena

Score out of 1 (win 1, draw 0.5) over 16 games, alternating who moves first. The self-play player searches 200 simulations per move.

| Generation | vs greedy | vs MCTS 200 | vs MCTS 1000 |
| ---: | ---: | ---: | ---: |
| 0 | 0.25 | 0.19 | 0.06 |
| 3 | 0.53 | 0.34 | 0.12 |
| 6 | 0.69 | 0.38 | 0.12 |
| 9 | 0.66 | 0.22 | 0.12 |
| 12 | 0.28 | 0.31 | 0.16 |

## Final network (generation 12) against MCTS with 1,000 random playouts

| Simulations per move | Score |
| ---: | ---: |
| 0 (network alone) | 0.00 |
| 10 | 0.00 |
| 40 | 0.00 |
| 200 | 0.16 |
| 800 | 0.44 |
