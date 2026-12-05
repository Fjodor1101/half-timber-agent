"""Extraction of planar branches from tree skeletons, on a small synthetic tree."""

import numpy as np
import pytest

pytest.importorskip("networkx")

import itertools

from halftimber.scan import Settings, Skeleton, cut_pieces, read_skeleton, save_pieces
from halftimber.scan.pieces import bow
from halftimber.scan.planar import out_of_plane, planar_parts
from halftimber.scan.skeleton import branches_between_forks, thick_graph, trim_at_forks

STEP = 0.05  # m between the points of the skeleton
TRUNK_RADIUS, LIMB_RADIUS, TWIG_RADIUS = 0.25, 0.15, 0.02


def synthetic_tree() -> tuple[Skeleton, dict[str, list[int]]]:
    """A straight trunk of 6 m that forks into a curved limb in the xz plane and a straight limb.

    A thin twig grows from the trunk, and a third limb starts 4 cm beside the trunk without an edge to it.
    """
    t = np.arange(1, 1000) * STEP
    parts = {
        "trunk": (np.column_stack([0 * t[:120], 0 * t[:120], t[:120]]), TRUNK_RADIUS, None),
        "curved": (_arc(radius=4.0, angle=0.8, centre=np.array([4.0, 0, 6.0])), LIMB_RADIUS, 119),
        "straight": (np.column_stack([-t[:90], 0 * t[:90], t[:90]]) / np.sqrt(2) + [0, 0, 6], LIMB_RADIUS, 119),
        "twig": (np.column_stack([0 * t[:20], t[:20], 2 + 0 * t[:20]]), TWIG_RADIUS, 39),
        "loose": (np.column_stack([0.04 + 0 * t[:40], STEP - t[:40], 0.5 + 0.3 * (t[:40] - STEP)]), LIMB_RADIUS, None),
    }
    points, radii, edges, index = [], [], [], {}
    for name, (coords, radius, parent) in parts.items():
        first = len(points)
        index[name] = list(range(first, first + len(coords)))
        points += list(coords)
        radii += [radius] * len(coords)
        edges += [(i, i + 1) for i in range(first, first + len(coords) - 1)]
        if parent is not None:
            edges.append((parent, first))
    return Skeleton(np.array(points, dtype=float), np.array(radii), np.array(edges)), index


def _arc(radius: float, angle: float, centre: np.ndarray) -> np.ndarray:
    """A circular arc in the xz plane that starts upwards at `centre - (radius, 0, 0)` and bends to +x."""
    phi = np.pi - np.arange(1, int(radius * angle / STEP) + 1) * STEP / radius
    return centre + radius * np.column_stack([np.cos(phi), np.zeros_like(phi), np.sin(phi)])


def test_thin_parts_are_dropped_and_loose_branches_joined():
    skeleton, index = synthetic_tree()
    graph = thick_graph(skeleton, min_diameter=0.2, snap_distance=0.1)
    assert not set(index["twig"]) & set(graph.nodes())
    assert graph.degree(index["loose"][0]) == 2  # joined to the trunk
    assert graph.has_edge(index["loose"][0], index["trunk"][9])


def test_branches_are_split_at_forks_and_trimmed_towards_the_root():
    skeleton, index = synthetic_tree()
    graph = thick_graph(skeleton, min_diameter=0.2, snap_distance=0.1)
    branches = branches_between_forks(graph)
    assert sorted(len(branch) for branch in branches) == sorted(
        [10, 111, len(index["curved"]) + 1, len(index["straight"]) + 1, len(index["loose"]) + 1]
    )
    trimmed = trim_at_forks(branches, graph, skeleton, trim_diameters=2.0)
    fork = skeleton.points[index["trunk"][-1]]
    for name in ("curved", "straight"):
        branch = next(b for b in trimmed if set(b) <= set(index[name]))
        gap = min(np.linalg.norm(skeleton.points[branch[end]] - fork) for end in (0, -1))
        assert 2.0 * 2 * TRUNK_RADIUS - STEP <= gap <= 2.0 * 2 * TRUNK_RADIUS + STEP + 1e-9


def test_planar_parts():
    t = np.linspace(0, 4 * np.pi, 200)
    helix = np.column_stack([np.cos(t), np.sin(t), 0.2 * t])
    parts = planar_parts(helix, tolerance=0.05)
    assert len(parts) > 1
    assert parts[0][0] == 0
    assert parts[-1][1] == len(helix) - 1
    assert all(a[1] == b[0] for a, b in itertools.pairwise(parts))
    assert all(out_of_plane(helix[first : last + 1]) <= 0.05 for first, last in parts)

    arc = _arc(radius=4.0, angle=0.8, centre=np.zeros(3))
    assert planar_parts(arc, tolerance=0.05) == [(0, len(arc) - 1)]


def test_bow_of_a_circular_arc():
    radius, angle = 3.0, 0.6
    phi = np.linspace(-angle / 2, angle / 2, 301)
    arc = np.column_stack([radius * np.sin(phi), radius * np.cos(phi), np.zeros_like(phi)])
    sagitta, chord = radius * (1 - np.cos(angle / 2)), 2 * radius * np.sin(angle / 2)
    relative, height = bow(arc)
    assert height == pytest.approx(sagitta, rel=1e-6)
    assert relative == pytest.approx(sagitta * 100 / chord, rel=1e-6)


def test_members_are_cut_from_the_straightest_timber(tmp_path):
    skeleton, _ = synthetic_tree()
    cutting = cut_pieces([skeleton], Settings(members=(("beam", 4.0, 1), ("post", 3.0, 1))))
    beam, post = cutting.members
    assert beam.role == "beam"
    assert beam.length == pytest.approx(4.0, abs=STEP)
    assert np.ptp(beam.points[:, 0]) < 1e-9  # from the trunk
    assert post.role == "post"
    assert post.bow <= 1.0
    assert [piece.role for piece in cutting.curved] == ["curved"]
    assert cutting.curved[0].bow > 1.0
    assert all(piece.bow <= 1.0 for piece in cutting.straight)

    save_pieces(cutting.curved, tmp_path / "curved.obj")
    lines = (tmp_path / "curved.obj").read_text(encoding="utf-8").splitlines()
    assert sum(line.startswith("l ") for line in lines) == 1


def test_skeleton_file(tmp_path):
    plyfile = pytest.importorskip("plyfile")
    skeleton, _ = synthetic_tree()
    vertices = np.array(
        [(*point, radius) for point, radius in zip(skeleton.points, skeleton.radii)],
        dtype=[("x", "f8"), ("y", "f8"), ("z", "f8"), ("radius", "f8")],
    )
    edges = np.array([(list(edge),) for edge in skeleton.edges], dtype=[("vertex_indices", "i4", (2,))])
    path = tmp_path / "tree_skeleton.ply"
    plyfile.PlyData(
        [plyfile.PlyElement.describe(vertices, "vertex"), plyfile.PlyElement.describe(edges, "edge")]
    ).write(str(path))
    loaded = read_skeleton(path)
    assert loaded.name == "tree_skeleton"
    assert np.array_equal(loaded.points, skeleton.points)
    assert np.array_equal(loaded.radii, skeleton.radii)
    assert np.array_equal(loaded.edges, skeleton.edges)
