# Day 001 · Smart Traffic Navigator

A small city of five intersections, drawn with Python's `turtle`. A yellow car drives the fastest route from **A** to **D**. Press **T** to jam the road between **E** and **A**, and the route changes in front of you.

![Normal vs. congested route times](traffic_comparison.png)

## Run it

```powershell
cd projects\001-smart-traffic-navigator
py main.py            # the animated city (T toggles the traffic jam)
py analyze.py         # average route time per condition -> traffic_comparison.png
```

`analyze.py` needs `pandas` and `matplotlib` (`py -m pip install pandas matplotlib`). `main.py` only uses the standard library.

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

## What I learned

- Dijkstra is greedy, and that is safe only because travel times are never negative.
- Keeping `previous[]` is what turns "the shortest time" into "the shortest route".
- A simulation is much more convincing with a log and a chart than with a screenshot.
