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


def astar(graph, coords, source, destination, speed):
    """A*: Dijkstra that also looks ahead.

    Each frontier entry is ordered by (time so far + a guess of the time left).
    The guess is the straight-line distance divided by the fastest speed on any
    road, so it never overestimates and the route found is still the fastest.
    Returns (route, minutes, intersections settled).
    """
    gx, gy = coords[destination]

    def guess(node):
        x, y = coords[node]
        return ((x - gx) ** 2 + (y - gy) ** 2) ** 0.5 / speed

    best = {source: 0}
    previous = {source: None}
    frontier = [(guess(source), 0, source)]
    settled = set()
    while frontier:
        _, time, node = heapq.heappop(frontier)
        if node in settled:
            continue
        settled.add(node)
        if node == destination:
            break
        for neighbour, minutes in graph.get(node, ()):
            candidate = time + minutes
            if candidate < best.get(neighbour, float("inf")):
                best[neighbour] = candidate
                previous[neighbour] = node
                heapq.heappush(frontier, (candidate + guess(neighbour), candidate, neighbour))
    if destination not in settled:
        return [], float("inf"), len(settled)
    route, node = [], destination
    while node is not None:
        route.append(node)
        node = previous[node]
    return route[::-1], best[destination], len(settled)


def max_speed(graph, coords):
    """Fastest distance-per-minute over all roads: what makes the A* guess safe."""
    fastest = 0.0
    for a, edges in graph.items():
        for b, minutes in edges:
            (x1, y1), (x2, y2) = coords[a], coords[b]
            if minutes > 0:
                fastest = max(fastest, ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5 / minutes)
    return fastest or 1.0
