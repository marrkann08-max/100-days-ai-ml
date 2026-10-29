# Day 001 · Smart Traffic Navigator

A small city of five intersections, drawn with Python's `turtle`. A yellow car drives the fastest route from **A** to **D**. Press **T** to jam the road between **E** and **A**, and the route changes in front of you.

![Normal vs. congested route times](traffic_comparison.png)

## Run it

Double-click `run.cmd`, or from a terminal:

```powershell
cd projects-smart-traffic-navigator
.un.cmd            # the animated city (T toggles the traffic jam)
.un.cmd analyze    # average route time per condition -> traffic_comparison.png
.un.cmd bench      # route finder benchmark, rush hour and the search picture -> results/
.un.cmd test       # 10 tests
```

`main.py`, `routing.py`, `benchmark.py` and `rush_hour.py` only use the standard library. `analyze.py` and `draw_search.py` need `pandas` and `matplotlib` (`requirements.txt`; `run.cmd` installs them).

## How it works

1. **The city is a graph.** Intersections are nodes; roads are edges weighted by travel time in minutes.
2. **Dijkstra's algorithm** finds the fastest route: keep a best-known time for every intersection, repeatedly settle the closest unsettled one, and relax the roads leaving it. `previous[]` remembers where each best time came from, so the route can be read backwards from the destination.
3. **Traffic changes a weight.** A jam raises road E–A from 6 to 15 minutes. The fastest route flips from `A → E → D` (10 min) to `A → B → C → D` (12 min).
4. **Every run is logged** to `traffic_experiments.csv`, and `analyze.py` turns the log into the chart above.

## Results

| Condition | Fastest route | Time |
| --- | --- | ---: |
| Normal | A → E → D | 10 min |
| Jam on E–A | A → B → C → D | 12 min |

The jam made road E–A 2.5× slower, but the trip only got 20% longer, because a different route was nearly as good. That gap is the whole point of rerouting.

## Scaling up

`main.py` finds the next intersection by scanning all of them, which is fine for 5. To see how that holds up, `routing.py` adds a heap-based Dijkstra and **A\***, and `city.py` builds grid cities with fast avenues every 4 blocks and 8% of side streets closed. `benchmark.py` times all three ([full table](results/benchmark.md)):

| Intersections | main.py scan | Heap Dijkstra | A* | Settled by Dijkstra | Settled by A* |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.7 ms | 0.11 ms | 0.08 ms | 56 | 23 |
| 400 | 8.2 ms | 0.35 ms | 0.17 ms | 177 | 55 |
| 1,600 | 159 ms | 2.1 ms | 1.3 ms | 947 | 421 |
| 6,400 | too slow | 7.3 ms | 2.8 ms | 2,862 | 871 |

- The scan grows with the square of the city: 4× the intersections, about 20× the time.
- A heap turns that into almost linear growth. At 1,600 intersections it is 75× faster.
- A\* settles a third as many intersections as Dijkstra, because its straight-line guess steers the search towards the destination instead of spreading out in every direction. All three always agree on the travel time; the benchmark asserts it.

![Intersections settled by Dijkstra and A* on the same trip](results/search.png)

`draw_search.py` shows why: on this diagonal trip Dijkstra (left) settles intersections in every direction, A\* (right) mostly inside the band between start and goal. The two green routes look different but take exactly the same time; a grid has many equally fast staircases. On this trip the saving is smaller than in the benchmark, because straight-line distance underestimates block-by-block travel on a grid.

## Rush hour: what does rerouting save?

`rush_hour.py` slows every avenue down and drives 300 random trips across a 40 × 40 city twice: once on the route you'd take from habit (fastest in free flow) and once on a route recomputed for rush hour ([table](results/rush_hour.md)).

| Avenues slower by | Trips rerouted | Habit | Navigator | Saved |
| ---: | ---: | ---: | ---: | ---: |
| 1.5× | 7% | 10.1 min | 10.1 min | 0.3% |
| 2× | 85% | 13.2 min | 13.2 min | 0.7% |
| 3× | 98% | 19.5 min | 13.3 min | 32% |
| 4× | 98% | 25.7 min | 13.4 min | 48% |

There is a tipping point, not a gradual gain. Avenues are twice as fast as side streets, so until they slow down by more than 2× the habit route is still about as good (at exactly 2× they tie, which is why so many trips "reroute" for almost no gain). Past 2× the side streets win, and the navigator's trip time barely moves while the habit trip keeps getting worse.

## What I learned

- Dijkstra is greedy, and that is safe only because travel times are never negative.
- Keeping `previous[]` is what turns "the shortest time" into "the shortest route".
- A simulation is much more convincing with a log and a chart than with a screenshot.
