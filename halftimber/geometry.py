"""Planar geometry of branches, the pieces cut from them, and the cells they divide."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from shapely import LineString, Point, Polygon
from shapely.ops import split, substring

from halftimber.config import N_STATIONS, NODE_TOLERANCE

# The pieces that can be cut from a branch are tabulated for this many chords, at these fractions of each chord.
PIECE_CHORDS = 8
PIECE_FRACTIONS = np.arange(1, 8) / 8


@dataclass(eq=False)
class Branch:
    """A branch or offcut in the stock, as a planar polyline.

    The base lies at the origin and the tip on the positive x axis, so y is the offset from the chord.
    """

    coords: np.ndarray
    source: int = -1  # index of the original branch in the stock
    is_offcut: bool = False

    @classmethod
    def from_points(cls, points: np.ndarray, source: int = -1, is_offcut: bool = False) -> Branch:
        """Create a branch from a 2D or 3D polyline in any position."""
        return cls(_normalise(points), source, is_offcut)

    @cached_property
    def chord(self) -> float:
        """Straight distance from base to tip."""
        return float(self.coords[-1, 0])

    @cached_property
    def relative_bow(self) -> float:
        """Largest offset from the chord, relative to the chord."""
        return float(np.abs(self.coords[:, 1]).max()) / self.chord

    @cached_property
    def reach(self) -> float:
        """Longest chord of any piece cut from the base."""
        return float(np.hypot(self.coords[:, 0], self.coords[:, 1]).max())

    @cached_property
    def station_offsets(self) -> np.ndarray:
        """Offsets from the chord at evenly spaced points between base and tip."""
        return points_along(self.coords, N_STATIONS - 1)[1:-1, 1]

    @cached_property
    def pieces(self) -> np.ndarray:
        """Shapes of the pieces that can be cut from the base: chord [m], then offsets relative to the chord."""
        chords = [self.reach * i / PIECE_CHORDS for i in range(1, PIECE_CHORDS + 1)]
        return np.array([[chord / 1e3, *(piece_profile(self, chord) / chord)] for chord in chords])


def _normalise(points: np.ndarray) -> np.ndarray:
    """Project a polyline onto its best-fit plane, with the base at the origin and the tip on the x axis."""
    points = np.asarray(points, dtype=float)
    if points.shape[1] == 2:
        points = np.column_stack([points, np.zeros(len(points))])
    centred = points - points.mean(axis=0)
    _, _, axes = np.linalg.svd(centred, full_matrices=False)
    planar = centred @ axes[:2].T
    planar -= planar[0]
    angle = np.arctan2(planar[-1, 1], planar[-1, 0])
    cos, sin = np.cos(angle), np.sin(angle)
    x = cos * planar[:, 0] + sin * planar[:, 1]
    y = -sin * planar[:, 0] + cos * planar[:, 1]
    return np.column_stack([x, y])


# ---------------------------------------------------------------------------------------------------
# Polylines
# ---------------------------------------------------------------------------------------------------


def arc_lengths(coords: np.ndarray) -> np.ndarray:
    """Distance along the polyline at each of its vertices."""
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(coords, axis=0).T))])


def points_along(coords: np.ndarray, n_intervals: int) -> np.ndarray:
    """``n_intervals + 1`` points at equal arc-length spacing, including both ends of the polyline."""
    arc = arc_lengths(coords)
    points = [coords[0]]
    for k in range(1, n_intervals):
        distance = arc[-1] * k / n_intervals
        i = min(int(np.searchsorted(arc, distance, side="right")) - 1, len(coords) - 2)
        fraction = (distance - arc[i]) / (arc[i + 1] - arc[i])
        points.append(coords[i] + fraction * (coords[i + 1] - coords[i]))
    points.append(coords[-1])
    return np.array(points)


def offsets_from_chord(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Signed distances of points from the line start -> end (positive to the left)."""
    direction = (end - start) / np.hypot(*(end - start))
    relative = points - start
    return direction[0] * relative[:, 1] - direction[1] * relative[:, 0]


# ---------------------------------------------------------------------------------------------------
# Cutting a piece from a branch
# ---------------------------------------------------------------------------------------------------


def cut_piece(
    branch: Branch, start: np.ndarray, end: np.ndarray, flip: bool
) -> tuple[LineString, np.ndarray | None] | None:
    """Cut a piece from the base of a branch so that it spans exactly from ``start`` to ``end``.

    Returns the piece in position and the coordinates of the offcut (``None`` if nothing is left), or
    ``None`` if the branch is too short. ``flip`` mirrors the piece, so that it bows to the other side.
    """
    coords = branch.coords.copy()
    if flip:
        coords[:, 1] *= -1
    cut = _cut_point(coords, math.dist(start, end))
    if cut is None:
        return None
    segment, point = cut

    # Vertices that (almost) coincide with the cut would leave a zero-length element in the analysis.
    head, tail = list(coords[: segment + 1]), list(coords[segment + 1 :])
    while len(head) > 1 and math.dist(head[-1], point) <= NODE_TOLERANCE:
        head.pop()
    if tail and math.dist(tail[0], point) <= NODE_TOLERANCE:
        tail.pop(0)
    offcut = np.vstack([point, *tail]) if tail else None

    piece = np.vstack([*head, point])
    angle = math.atan2(end[1] - start[1], end[0] - start[0]) - math.atan2(point[1], point[0])
    cos, sin = math.cos(angle), math.sin(angle)
    placed = np.column_stack(
        [
            cos * piece[:, 0] - sin * piece[:, 1] + start[0],
            sin * piece[:, 0] + cos * piece[:, 1] + start[1],
        ]
    )
    placed[0], placed[-1] = start, end
    return LineString(placed), offcut


def piece_profile(branch: Branch, chord: float) -> np.ndarray:
    """Offsets from its chord of the piece that :func:`cut_piece` would cut, at ``PIECE_FRACTIONS``."""
    cut = _cut_point(branch.coords, chord)
    if cut is None:
        return np.zeros(len(PIECE_FRACTIONS))
    segment, point = cut
    piece = np.vstack([branch.coords[: segment + 1], point])
    direction = point / np.hypot(*point)
    along = (piece @ direction) / chord
    offsets = direction[0] * piece[:, 1] - direction[1] * piece[:, 0]
    order = np.argsort(along, kind="stable")  # a crooked piece can double back
    return np.interp(PIECE_FRACTIONS, along[order], offsets[order])


def _cut_point(coords: np.ndarray, distance: float) -> tuple[int, np.ndarray] | None:
    """First point along a branch at a straight distance from its base, with the segment it lies on."""
    for i in range(len(coords) - 1):
        start, step = coords[i], coords[i + 1] - coords[i]
        # |start + t step| = distance, solved for t
        a = float(step @ step)
        b = 2.0 * float(start @ step)
        c = float(start @ start) - distance * distance
        discriminant = b * b - 4.0 * a * c
        if a < 1e-18 or discriminant < 0.0:
            continue
        root = math.sqrt(discriminant)
        for t in ((-b - root) / (2.0 * a), (-b + root) / (2.0 * a)):
            if -1e-12 <= t <= 1.0 + 1e-12:
                return i, start + min(max(t, 0.0), 1.0) * step
    return None


# ---------------------------------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------------------------------


def runs_inside(piece: LineString, cell: Polygon, margin: float = 1.0) -> bool:
    """Whether a piece touches the boundary of a cell only at its two ends."""
    if piece.length <= 2.0 * margin:
        return False
    return cell.contains_properly(substring(piece, margin, piece.length - margin))


def split_cell(cell: Polygon, piece: LineString) -> list[Polygon] | None:
    """The two parts into which a piece divides a cell, or ``None`` if it does not divide it in two."""
    if Point(piece.coords[0]).distance(Point(piece.coords[-1])) < 1e-3:
        return None
    parts = [part for part in split(cell, _extend(piece)).geoms if isinstance(part, Polygon)]
    return parts if len(parts) == 2 else None


def _extend(line: LineString, distance: float = 1.0) -> LineString:
    """Extend a polyline at both ends, so that it crosses the boundary it ends on."""
    coords = np.array(line.coords)
    before = coords[0] - coords[1]
    after = coords[-1] - coords[-2]
    return LineString(
        np.vstack(
            [
                coords[0] + before / np.linalg.norm(before) * distance,
                coords,
                coords[-1] + after / np.linalg.norm(after) * distance,
            ]
        )
    )
