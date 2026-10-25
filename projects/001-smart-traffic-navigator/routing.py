"""Route finding on any road graph, separate from the turtle drawing in main.py.

A graph is a dict: intersection -> list of (neighbour, minutes).
main.py's version of Dijkstra scans every intersection to find the closest one,
which is fine for 5 intersections but O(V^2). This one keeps the frontier in a
binary heap, so it is O((V + E) log V) and handles cities with thousands of
intersections.
"""
import heapq


def graph_from_roads(travel_times):
    """Two-way graph from {(a, b): minutes}."""
    graph = {}
    for (a, b), minutes in travel_times.items():
        if minutes < 0:
            raise ValueError(f"road {a}-{b} has a negative travel time")
        graph.setdefault(a, []).append((b, minutes))
        graph.setdefault(b, []).append((a, minutes))
    return graph


def dijkstra(graph, source, destination):
    """(route, minutes). An unreachable destination gives ([], inf)."""
    best = {source: 0}
    previous = {source: None}
    frontier = [(0, source)]
    settled = set()
    while frontier:
        time, node = heapq.heappop(frontier)
        if node in settled:
            continue                      # an outdated entry: a faster one was already settled
        settled.add(node)
        if node == destination:
            break
        for neighbour, minutes in graph.get(node, ()):
            candidate = time + minutes
            if candidate < best.get(neighbour, float("inf")):
                best[neighbour] = candidate
                previous[neighbour] = node
                heapq.heappush(frontier, (candidate, neighbour))
    if destination not in settled:
        return [], float("inf")
    route = []
    node = destination
    while node is not None:
        route.append(node)
        node = previous[node]
    return route[::-1], best[destination]
