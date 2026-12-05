"""Splitting a branch into parts that each lie in one plane."""

from __future__ import annotations

import itertools

import networkx as nx
import numpy as np


def out_of_plane(points: np.ndarray) -> float:
    """Largest distance of the points from their best-fitting plane."""
    centred = points - points.mean(axis=0)
    normal = np.linalg.svd(centred, full_matrices=False)[2][-1]
    return float(np.abs(centred @ normal).max())


def planar_parts(points: np.ndarray, tolerance: float) -> list[tuple[int, int]]:
    """Split a polyline into consecutive parts that each lie within `tolerance` of a plane.

    Every part from point i to point j that is planar enough is an edge of a graph, with the weight 1 / (j - i)².
    The shortest path from the first to the last point then prefers few and long parts. A part is not extended
    further once a point leaves the tolerance. Neighbouring parts share their end point. Returns the first and last
    index of each part, or nothing if no planar path exists.
    """
    n = len(points)
    if n < 4:
        return [(0, n - 1)]
    graph = nx.DiGraph()
    for i in range(n):
        graph.add_node(i)
        for j in range(i + 2, n):
            if out_of_plane(points[i : j + 1]) > tolerance:
                break
            graph.add_edge(i, j, weight=1.0 / (j - i) ** 2)
    try:
        path = nx.shortest_path(graph, source=0, target=n - 1, weight="weight")
    except nx.NetworkXNoPath:
        return []
    return list(itertools.pairwise(path))
