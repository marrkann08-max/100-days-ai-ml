"""Picture of what Dijkstra and A* explore on the same trip -> results/search.png."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from city import AVENUE_KMH, BLOCK_M, grid_city, minutes
from routing import astar, graph_from_roads, max_speed

N = 40


def explored(graph, coords, a, b, speed):
    """Route and the set of settled intersections, by re-running A* with a recorder."""
    import heapq
    gx, gy = coords[b]
    guess = (lambda n: ((coords[n][0] - gx) ** 2 + (coords[n][1] - gy) ** 2) ** 0.5 / speed) if speed else (lambda n: 0)
    best, prev, settled, frontier = {a: 0}, {a: None}, [], [(guess(a), 0, a)]
    done = set()
    while frontier:
        _, t, n = heapq.heappop(frontier)
        if n in done:
            continue
        done.add(n)
        settled.append(n)
        if n == b:
            break
        for m, w in graph[n]:
            if t + w < best.get(m, float("inf")):
                best[m], prev[m] = t + w, n
                heapq.heappush(frontier, (t + w + guess(m), t + w, m))
    route, n = [], b
    while n is not None:
        route.append(n)
        n = prev[n]
    return route[::-1], settled


def main():
    roads, coords = grid_city(N, seed=7)
    graph = graph_from_roads(roads)
    a, b = (3, 5), (34, 30)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), facecolor="#101827")
    for ax, (title, speed) in zip(axes, [("Dijkstra", 0), ("A*", max_speed(graph, coords))]):
        route, settled = explored(graph, coords, a, b, speed)
        ax.set_facecolor("#101827")
        fast = minutes(BLOCK_M, AVENUE_KMH)
        for (p, q), w in roads.items():
            (x1, y1), (x2, y2) = coords[p], coords[q]
            ax.plot([x1, x2], [y1, y2], color="#55657d" if abs(w - fast) < 1e-12 else "#2a3446",
                    lw=2 if abs(w - fast) < 1e-12 else 1, zorder=1)
        xs, ys = zip(*(coords[n] for n in settled))
        ax.scatter(xs, ys, s=9, color="#38bdf8", alpha=0.55, zorder=2)
        rx, ry = zip(*(coords[n] for n in route))
        ax.plot(rx, ry, color="#a3e635", lw=3.5, zorder=3)
        ax.set_title(f"{title}: {len(settled)} intersections settled", color="white", fontsize=13)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    out = Path(__file__).with_name("results")
    out.mkdir(exist_ok=True)
    fig.savefig(out / "search.png", dpi=110, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
