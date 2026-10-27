# Route finder benchmark

Grid cities with avenues every 4 blocks and 8% of side streets closed; corner to corner plus 20 random pairs per size. Times are per route.

| Intersections | main.py scan | Heap Dijkstra | A* | Settled: Dijkstra | Settled: A* |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.7 ms | 0.11 ms | 0.08 ms | 56 | 23 |
| 400 | 8.2 ms | 0.35 ms | 0.17 ms | 177 | 55 |
| 1,600 | 158.9 ms | 2.15 ms | 1.29 ms | 947 | 421 |
| 6,400 | (too slow) | 7.31 ms | 2.83 ms | 2,862 | 871 |
