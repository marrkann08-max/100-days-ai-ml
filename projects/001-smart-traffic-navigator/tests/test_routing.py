import itertools
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routing import astar, dijkstra, graph_from_roads, max_speed   # noqa: E402

CITY = {("A", "B"): 4, ("B", "C"): 5, ("C", "D"): 3, ("D", "E"): 4, ("E", "A"): 6}


def brute_force(graph, source, destination):
    """Try every simple path. Only usable on tiny graphs, which is the point: it is obviously right."""
    nodes = [n for n in graph if n not in (source, destination)]
    best = ([], float("inf"))
    for k in range(len(nodes) + 1):
        for middle in itertools.permutations(nodes, k):
            path = [source, *middle, destination]
            edges = [dict(graph[a]).get(b) for a, b in zip(path, path[1:])]
            if None not in edges and sum(edges) < best[1]:
                best = (path, sum(edges))
    return best


class RoutingTests(unittest.TestCase):
    def test_normal_traffic(self):
        self.assertEqual(dijkstra(graph_from_roads(CITY), "A", "D"), (["A", "E", "D"], 10))

    def test_jam_reroutes(self):
        jammed = {**CITY, ("E", "A"): 15}
        self.assertEqual(dijkstra(graph_from_roads(jammed), "A", "D"), (["A", "B", "C", "D"], 12))

    def test_unreachable(self):
        graph = graph_from_roads({("A", "B"): 1, ("C", "D"): 1})
        self.assertEqual(dijkstra(graph, "A", "D"), ([], float("inf")))

    def test_negative_times_rejected(self):
        with self.assertRaises(ValueError):
            graph_from_roads({("A", "B"): -1})

    def test_matches_brute_force_on_random_cities(self):
        rng = random.Random(0)
        for _ in range(200):
            names = "ABCDEF"
            roads = {(a, b): rng.randint(1, 9) for a, b in itertools.combinations(names, 2) if rng.random() < 0.5}
            graph = graph_from_roads(roads)
            if "A" not in graph or "F" not in graph:
                continue
            got, expected = dijkstra(graph, "A", "F"), brute_force(graph, "A", "F")
            self.assertEqual(got[1], expected[1])


class AStarTests(unittest.TestCase):
    COORDS = {"A": (-150, 0), "B": (0, 100), "C": (0, -100), "D": (150, 0), "E": (0, 0)}

    def test_same_answer_as_dijkstra_on_the_demo_city(self):
        graph = graph_from_roads(CITY)
        route, minutes, _ = astar(graph, self.COORDS, "A", "D", max_speed(graph, self.COORDS))
        self.assertEqual((route, minutes), dijkstra(graph, "A", "D"))

    def test_guess_never_overestimates(self):
        graph = graph_from_roads(CITY)
        speed = max_speed(graph, self.COORDS)
        for node in self.COORDS:
            true_time = dijkstra(graph, node, "D")[1]
            x, y = self.COORDS[node]
            self.assertLessEqual(((x - 150) ** 2 + y ** 2) ** 0.5 / speed, true_time + 1e-9)

    def test_random_grids_match_dijkstra(self):
        rng = random.Random(1)
        n = 12
        coords = {(i, j): (i * 100, j * 100) for i in range(n) for j in range(n)}
        roads = {}
        for i, j in coords:
            for di, dj in ((1, 0), (0, 1)):
                if (i + di, j + dj) in coords and rng.random() < 0.85:
                    roads[(i, j), (i + di, j + dj)] = rng.uniform(1, 4)
        graph = graph_from_roads(roads)
        speed = max_speed(graph, coords)
        for _ in range(30):
            a, b = rng.choice(list(graph)), rng.choice(list(graph))
            self.assertAlmostEqual(astar(graph, coords, a, b, speed)[1], dijkstra(graph, a, b)[1])


if __name__ == "__main__":
    unittest.main()
