# Q-learning vs. SARSA

20 random mazes (11 x 15, extra openings, 14 lava cells), 1500 episodes each, epsilon fixed at 0.1.

| Method | Learning rate | Lava deaths (all episodes) | Greedy route vs. shortest | Route cells next to lava | Exit reached (last 300) | Timed out (last 300) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q-learning | 0.1 | 9.0% | 1.00x | 2.4 | 93.4% | 0.0% |
| SARSA | 0.1 | 8.7% | 1.00x | 2.2 | 93.0% | 0.2% |
| Q-learning | 0.5 | 7.4% | 1.00x | 2.2 | 93.6% | 0.0% |
| SARSA | 0.5 | 9.5% | 1.00x | 1.8 | 60.5% | 31.4% |
