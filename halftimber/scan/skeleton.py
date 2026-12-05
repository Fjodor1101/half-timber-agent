"""Tree skeletons from AdTree, and the branches between their forks."""

from __future__ import annotations

import collections
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree


@dataclass(eq=False)
class Skeleton:
    """The skeleton of a tree: points with the radius of the branch there, and the edges between them."""

    points: np.ndarray  # (n, 3), m
    radii: np.ndarray  # (n,), m
    edges: np.ndarray  # (m, 2), indices of points
    name: str = ""


def read_skeleton(path: str | Path) -> Skeleton:
    """Read a skeleton in AdTree's PLY format: vertices with x, y, z and radius, and edges between two vertices."""
    from plyfile import PlyData  # optional dependency, see pyproject.toml

    ply = PlyData.read(str(path))
    vertices = ply["vertex"]
    points = np.column_stack([vertices["x"], vertices["y"], vertices["z"]]).astype(float)
    radii = np.asarray(vertices["radius"], dtype=float)
    edges = np.array([[int(i) for i in edge[:2]] for edge in ply["edge"]["vertex_indices"]], dtype=int)
    return Skeleton(points, radii, edges.reshape(-1, 2), Path(path).stem)


def thick_graph(skeleton: Skeleton, min_diameter: float, snap_distance: float) -> nx.Graph:
    """The skeleton without the edges where the branch is thinner than `min_diameter` at either end.

    Each end of a branch that is also an end in the whole skeleton is then joined to the nearest other point of the
    thick skeleton, if that lies within `snap_distance`. This restores forks where a branch starts next to another one
    without an edge between them.
    """
    is_thick = 2 * skeleton.radii >= min_diameter
    edges = [(int(u), int(v)) for u, v in skeleton.edges if is_thick[u] and is_thick[v]]
    whole = nx.Graph()
    whole.add_edges_from((int(u), int(v)) for u, v in skeleton.edges)
    thick = nx.Graph()
    thick.add_edges_from(edges)

    ends = [node for node in thick.nodes() if thick.degree(node) == 1 and whole.degree(node) == 1]
    end_set = set(ends)
    targets = [node for node in thick.nodes() if node not in end_set]
    if ends and targets:
        tree = cKDTree(skeleton.points[targets])
        for end in ends:
            distance, i = tree.query(skeleton.points[end])
            if distance <= snap_distance:
                edges.append((end, targets[i]))

    graph = nx.Graph()
    graph.add_edges_from(edges)
    return graph


def branches_between_forks(graph: nx.Graph) -> list[list[int]]:
    """Split the graph into chains of points between its ends and forks."""
    forks = {node for node in graph.nodes() if graph.degree(node) > 2}
    ends = [node for node in graph.nodes() if graph.degree(node) == 1]
    queue = collections.deque((node, next(iter(graph.neighbors(node)))) for node in ends)
    queue.extend((node, neighbour) for node in graph.nodes() if node in forks for neighbour in graph.neighbors(node))

    visited: set[tuple[int, int]] = set()
    branches = []
    while queue:
        start, current = queue.popleft()
        if _edge(start, current) in visited:
            continue
        visited.add(_edge(start, current))
        chain = [start, current]
        while current not in forks:
            onward = [node for node in graph.neighbors(current) if _edge(current, node) not in visited]
            if len(onward) != 1:
                break
            visited.add(_edge(current, onward[0]))
            current = onward[0]
            chain.append(current)
        branches.append(chain)
    return branches


def trim_at_forks(
    branches: list[list[int]], graph: nx.Graph, skeleton: Skeleton, trim_diameters: float
) -> list[list[int]]:
    """Shorten each branch at its end towards the root, if that end is a fork.

    The root is the lowest point. The skeleton is least reliable where branches separate, so `trim_diameters` times
    the diameter there is removed from the branch.
    """
    forks = {node for node in graph.nodes() if graph.degree(node) > 2}
    root = min(graph.nodes(), key=lambda node: skeleton.points[node, 2])
    depth = {root: 0}
    queue = collections.deque([root])
    while queue:
        node = queue.popleft()
        for neighbour in graph.neighbors(node):
            if neighbour not in depth:
                depth[neighbour] = depth[node] + 1
                queue.append(neighbour)

    trimmed = []
    for branch in branches:
        from_start = depth.get(branch[0], 0) <= depth.get(branch[-1], 0)
        fork = branch[0] if from_start else branch[-1]
        part = _trim(branch, skeleton.points, forks, trim_diameters * 2 * skeleton.radii[fork], from_start)
        if len(part) >= 2:
            trimmed.append(part)
    return trimmed


def _trim(branch: list[int], points: np.ndarray, forks: set[int], length: float, from_start: bool) -> list[int]:
    """Remove `length` of the branch from one end, if that end is a fork."""
    if len(branch) < 2 or length <= 0:
        return branch
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points[branch], axis=0), axis=1))])
    first, last = 0, len(branch)
    if from_start and branch[0] in forks:
        beyond = np.flatnonzero(arc >= length)
        if len(beyond) == 0:
            return []
        first = int(beyond[0])
    elif not from_start and branch[-1] in forks:
        beyond = np.flatnonzero(arc[-1] - arc >= length)
        if len(beyond) == 0:
            return []
        last = int(beyond[-1]) + 1
    part = branch[first:last]
    return part if len(part) >= 2 else []


def _edge(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u < v else (v, u)
