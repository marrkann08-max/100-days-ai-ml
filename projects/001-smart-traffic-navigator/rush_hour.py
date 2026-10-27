"""Rush hour: what does rerouting actually save?

Avenues fill up first. At rush hour every avenue segment takes `slowdown`
times longer. For 300 random trips, compare:
  * the route you would take from memory (fastest in free flow), driven in rush hour
  * the route a navigator recomputes for rush hour
Writes results/rush_hour.md.
"""
import random
from pathlib import Path

from city import AVENUE_KMH, BLOCK_M, grid_city, minutes
from routing import dijkstra, graph_from_roads

TRIPS = 300
SLOWDOWNS = [1.5, 2, 3, 4]


def rush(roads, slowdown):
    fast = minutes(BLOCK_M, AVENUE_KMH)
    return {k: v * slowdown if abs(v - fast) < 1e-12 else v for k, v in roads.items()}


def route_time(roads, route):
    return sum(roads.get((a, b), roads.get((b, a))) for a, b in zip(route, route[1:]))


def main():
    roads, coords = grid_city(40, seed=7)
    free = graph_from_roads(roads)
    rng = random.Random(0)
    nodes = list(free)
    trips = [(rng.choice(nodes), rng.choice(nodes)) for _ in range(TRIPS)]
    rows = []
    for k in SLOWDOWNS:
        jammed_roads = rush(roads, k)
        jammed = graph_from_roads(jammed_roads)
        changed, habit_total, nav_total, worst = 0, 0.0, 0.0, 0.0
        for a, b in trips:
            habit, _ = dijkstra(free, a, b)
            habit_time = route_time(jammed_roads, habit)
            nav, nav_time = dijkstra(jammed, a, b)
            changed += habit != nav
            habit_total += habit_time
            nav_total += nav_time
            worst = max(worst, habit_time - nav_time)
        rows.append((k, changed / TRIPS, habit_total / TRIPS, nav_total / TRIPS, worst))
        print(rows[-1])
    lines = ["# Rush hour", "",
             f"40 x 40 grid city, {TRIPS} random trips. 'Habit' drives the free-flow route in rush-hour traffic; "
             "'navigator' recomputes the route for rush hour.", "",
             "| Avenues slower by | Trips rerouted | Habit | Navigator | Saved | Biggest single saving |",
             "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k, ch, h, nv, w in rows:
        lines.append(f"| {k}x | {ch:.0%} | {h:.1f} min | {nv:.1f} min | {(h - nv) / h:.1%} | {w:.1f} min |")
    out = Path(__file__).with_name("results")
    out.mkdir(exist_ok=True)
    (out / "rush_hour.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
