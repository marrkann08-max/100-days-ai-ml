"""How much work do the three route finders do as the city grows?

For each city size: the O(V^2) scan from main.py, the heap Dijkstra and A*,
corner to corner and between 20 random pairs. Writes results/benchmark.md.
"""
import random
import time
from pathlib import Path

from city import grid_city
from routing import astar, dijkstra, graph_from_roads, max_speed

SIZES = [10, 20, 40, 80]
PAIRS = 20


def scan_dijkstra(graph, source, destination):
    """main.py's version, kept here unchanged in spirit: find the closest node by scanning them all."""
    dist = {n: float("inf") for n in graph}
    dist[source] = 0
    visited = set()
    while len(visited) < len(graph):
        current = min((n for n in graph if n not in visited), key=dist.get)
        if dist[current] == float("inf") or current == destination:
            break
        visited.add(current)
        for nb, m in graph[current]:
            if dist[current] + m < dist[nb]:
                dist[nb] = dist[current] + m
    return dist[destination]


def timed(fn, *args, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn(*args)
        best = min(best, time.perf_counter() - t)
    return out, best * 1000


def main():
    rows = []
    for n in SIZES:
        roads, coords = grid_city(n, seed=n)
        graph = graph_from_roads(roads)
        speed = max_speed(graph, coords)
        rng = random.Random(n)
        nodes = list(graph)
        pairs = [((0, 0), (n - 1, n - 1))] + [(rng.choice(nodes), rng.choice(nodes)) for _ in range(PAIRS)]
        scan_ms = heap_ms = astar_ms = 0.0
        heap_settled = astar_settled = 0
        for a, b in pairs:
            if n <= 40:
                t_scan, ms = timed(scan_dijkstra, graph, a, b, repeat=1)
                scan_ms += ms
            (_, t_heap), ms = timed(dijkstra, graph, a, b)
            heap_ms += ms
            (_, t_astar, settled), ms = timed(astar, graph, coords, a, b, speed)
            astar_ms += ms
            assert abs(t_heap - t_astar) < 1e-9 and (n > 40 or abs(t_heap - t_scan) < 1e-9)
            # count Dijkstra's settled nodes with A* and a zero guess
            heap_settled += astar(graph, {k: (0, 0) for k in coords}, a, b, 1.0)[2]
            astar_settled += settled
        k = len(pairs)
        rows.append((n * n, scan_ms / k if n <= 40 else None, heap_ms / k, astar_ms / k,
                     heap_settled / k, astar_settled / k))
        print(rows[-1])
    lines = ["# Route finder benchmark", "",
             f"Grid cities with avenues every 4 blocks and 8% of side streets closed; "
             f"corner to corner plus {PAIRS} random pairs per size. Times are per route.", "",
             "| Intersections | main.py scan | Heap Dijkstra | A* | Settled: Dijkstra | Settled: A* |",
             "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for v, scan, heap, ast, hs, as_ in rows:
        scan_txt = f"{scan:.1f} ms" if scan is not None else "(too slow)"
        lines.append(f"| {v:,} | {scan_txt} | {heap:.2f} ms | {ast:.2f} ms | {hs:,.0f} | {as_:,.0f} |")
    out = Path(__file__).with_name("results")
    out.mkdir(exist_ok=True)
    (out / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
