"""Cutting the planar parts of branches into frame members and the pieces of a stock.

The bow of a piece is measured as by the centreline method of Gorges et al. (2021): the centreline is smoothed with a
moving average over 0.2 m, and the bow is the largest distance of the smoothed centreline from the straight line
between its ends. It is given relative to the length of that line, in cm per m.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from halftimber.scan.planar import planar_parts
from halftimber.scan.skeleton import Skeleton, branches_between_forks, thick_graph, trim_at_forks

MIN_POINTS = 4  # fewest points of a piece


@dataclass(frozen=True)
class Settings:
    """How branches are extracted from skeletons and cut. The defaults produced the branches of the stocks."""

    min_diameter: float = 0.2  # m, thinner parts of the skeleton are dropped
    snap_distance: float = 0.1  # m, branch ends this close to another point are joined to it
    fork_trim: float = 2.0  # diameters removed where a branch leaves a fork
    planarity: float = 0.05  # m, largest distance of a part from its plane
    smoothing: float = 0.2  # m, length of the moving average along the centreline
    window_step: float = 0.05  # m, step at which windows for members are tried
    middle_cut_penalty: float = 1.1  # factor on the bow of a window in the middle of a part, falling to 1 at its ends
    min_length: float = 0.5  # m, shorter pieces are discarded
    straight_limit: float = 1.0  # cm/m, largest bow of a straight member or piece
    members: tuple[tuple[str, float, int], ...] = field(default=(("beam", 4.0, 2), ("post", 3.0, 2)))
    """Straight frame members to cut first: name, length in m, number."""


@dataclass(eq=False)
class Piece:
    """A planar part of a branch, or a window cut from one."""

    points: np.ndarray  # (k, 3), points of the skeleton
    smooth: np.ndarray  # (k, 3), smoothed centreline
    arc: np.ndarray  # (k,), length along the centreline from the first point
    tree: str
    bow: float = float("nan")  # cm/m
    role: str = ""

    @property
    def length(self) -> float:
        return float(self.arc[-1])

    def part(self, first: int, last: int) -> Piece:
        """The points from `first` to `last`, without smoothing them again."""
        arc = self.arc[first : last + 1]
        return Piece(self.points[first : last + 1], self.smooth[first : last + 1], arc - arc[0], self.tree)


@dataclass
class Cutting:
    """The result of cutting the trees: frame members, and curved and straight pieces for stocks."""

    members: list[Piece]
    curved: list[Piece]
    straight: list[Piece]


def cut_pieces(skeletons: list[Skeleton], settings: Settings = Settings()) -> Cutting:
    """Extract the planar parts of all trees, cut the members from the straightest of them and sort the rest."""
    parts = [part for skeleton in skeletons for part in planar_parts_of_tree(skeleton, settings)]
    available = [piece for piece in (_make_piece(part, settings) for part in parts) if piece is not None]

    members = []
    for name, length, count in sorted(settings.members, key=lambda member: member[1], reverse=True):
        for _ in range(count):
            choice = _straightest_window(available, length, settings)
            if choice is None:
                break
            index, (first, last, window_bow) = choice
            piece = available.pop(index)
            member = piece.part(first, last)
            member.bow, member.role = window_bow, name
            members.append(member)
            rest = [piece.part(0, first - 1)] if first > 0 else []
            rest += [piece.part(last + 1, len(piece.arc) - 1)] if last + 1 < len(piece.arc) else []
            available[index:index] = [part for part in rest if len(part.arc) >= MIN_POINTS]

    curved, straight = [], []
    for piece in available:
        if piece.length < settings.min_length:
            continue
        piece.bow = bow(piece.smooth)[0]
        is_straight = piece.bow <= settings.straight_limit
        piece.role = "straight" if is_straight else "curved"
        (straight if is_straight else curved).append(piece)
    curved.sort(key=lambda piece: piece.length, reverse=True)
    straight.sort(key=lambda piece: piece.length, reverse=True)
    return Cutting(members, curved, straight)


def planar_parts_of_tree(skeleton: Skeleton, settings: Settings) -> list[Piece]:
    """The planar parts of the thick branches of one tree, unsmoothed."""
    graph = thick_graph(skeleton, settings.min_diameter, settings.snap_distance)
    branches = trim_at_forks(branches_between_forks(graph), graph, skeleton, settings.fork_trim)
    parts = []
    for branch in branches:
        points = skeleton.points[branch]
        for first, last in planar_parts(points, settings.planarity):
            part = points[first : last + 1]
            parts.append(Piece(part, part, arc_length(part), skeleton.name))
    return parts


def arc_length(points: np.ndarray) -> np.ndarray:
    """Length along a polyline from its first point to each point."""
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])


def smooth_centreline(points: np.ndarray, arc: np.ndarray, window: float) -> np.ndarray:
    """Replace every point by the mean of the points within half the window along the centreline."""
    smooth = np.empty_like(points)
    for i in range(len(points)):
        first = np.searchsorted(arc, arc[i] - window / 2, side="left")
        end = np.searchsorted(arc, arc[i] + window / 2, side="right")
        smooth[i] = points[first:end].mean(axis=0)
    return smooth


def bow(points: np.ndarray) -> tuple[float, float]:
    """Bow of a centreline: largest distance from the line between its ends, in cm per m of that line, and in m."""
    start, chord = points[0], points[-1] - points[0]
    chord_length = np.linalg.norm(chord)
    inner = points[1:-1]
    if chord_length < 1e-10 or len(inner) == 0:
        return 0.0, 0.0
    along = ((inner - start) @ chord) / (chord @ chord)
    height = float(np.linalg.norm(inner - (start + along[:, None] * chord), axis=1).max())
    return height * 100.0 / chord_length, height


def save_pieces(pieces: list[Piece], path: str | Path) -> None:
    """Write the pieces as polylines of skeleton points to an OBJ file, in m."""
    lines, n = [], 0
    for piece in pieces:
        lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in piece.points]
        lines.append("l " + " ".join(str(n + i + 1) for i in range(len(piece.points))))
        n += len(piece.points)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _make_piece(part: Piece, settings: Settings) -> Piece | None:
    if part.length < settings.min_length or len(part.points) < MIN_POINTS:
        return None
    return Piece(part.points, smooth_centreline(part.points, part.arc, settings.smoothing), part.arc, part.tree)


def _straightest_window(
    pieces: list[Piece], length: float, settings: Settings
) -> tuple[int, tuple[int, int, float]] | None:
    """The piece and window of the given length with the least bow, if that is below the straight limit."""
    candidates = []
    for index, piece in enumerate(pieces):
        if piece.length < length:
            continue
        window = _best_window(piece, length, settings)
        if window is not None and window[2] <= settings.straight_limit:
            candidates.append((index, window))
    if not candidates:
        return None
    return min(candidates, key=lambda candidate: candidate[1][2])


def _best_window(piece: Piece, length: float, settings: Settings) -> tuple[int, int, float] | None:
    """The window of the given length with the least bow, with a penalty that keeps cuts near the ends of the piece.

    Windows start every `window_step` along the piece. Returns the first and last point and the bow (cm/m).
    """
    arc, total = piece.arc, piece.length
    if total < length:
        return None
    max_distance = (total - length) / 2
    best, best_score = None, float("inf")
    start = 0.0
    while start + length <= total + 1e-9:
        first = int(np.searchsorted(arc, start, side="left"))
        end = int(np.searchsorted(arc, start + length, side="right"))
        if end - first >= 3:
            window_bow = bow(piece.smooth[first:end])[0]
            last = min(end - 1, len(arc) - 1)
            distance_to_end = min(float(arc[first]), total - float(arc[last]))
            position = min(distance_to_end / max_distance, 1.0) if max_distance > 1e-9 else 0.0
            score = window_bow * (1.0 + (settings.middle_cut_penalty - 1.0) * position)
            if score < best_score:
                best, best_score = (first, last, window_bow), score
        start += settings.window_step
    return best
