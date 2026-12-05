"""Quick geometric checks that rule out placements before the exact geometry is computed.

A placement joins two stations on the boundary of a cell. It is *feasible* if

- both stations are open (see :meth:`WallGraph.open_stations`),
- the next branch can span the distance, and the piece is not too short,
- the stations do not lie on the same straight piece of timber,
- neither part of the divided cell is too small, and
- no window blocks the way.

The checks use the straight line between the stations, the chord. A feasible placement can therefore still fail,
because the piece bows out of the cell or into a window.

Lengths are in metres here, as in the observation. The agent repeats these checks for batches of observations
(:mod:`halftimber.agent.placement`).
"""

from __future__ import annotations

import numpy as np

from halftimber import config
from halftimber.config import N_STATIONS

MIN_CHORD = config.MIN_PIECE_LENGTH / 1e3
MIN_AREA = config.MIN_CELL_AREA / 1e6

CLEARANCE = config.WINDOW_CLEARANCE / 1e3
POINTS_PER_WINDOW_SIDE = 8
BOW_MARGIN = (1.25, 0.03)  # factor and allowance [m] on the bow of a piece, which is interpolated


def feasible_stations(obs: dict[str, np.ndarray]) -> np.ndarray:
    """For every (cell, member, station), whether a feasible placement starts or ends there."""
    feasible = np.zeros((*obs["cell_members"].shape, N_STATIONS), dtype=np.uint8)
    has_branch, reach = obs["next_branch"]
    if not has_branch:
        return feasible
    for cell in np.flatnonzero(obs["cell_mask"]):
        members = obs["cell_members"][cell]
        members = members[members >= 0]
        n_points = len(members) * (N_STATIONS - 1)
        stations = obs["stations"][members]
        points = stations.reshape(-1, 2)

        # Positions of the stations on the outline of the cell, counter-clockwise
        along = np.arange(N_STATIONS)
        along = np.where(obs["cell_member_forward"][cell, : len(members), None], along, along[::-1])
        position = (np.arange(len(members))[:, None] * (N_STATIONS - 1) + along).ravel() % n_points

        is_open = obs["station_open"][members].ravel() > 0
        line = np.repeat(obs["member_line"][members], N_STATIONS)
        offset = points[None] - points[:, None]
        chord = np.sqrt(offset[..., 0] * offset[..., 0] + offset[..., 1] * offset[..., 1])
        ok = is_open[:, None] & is_open[None]
        ok &= (chord >= np.float32(MIN_CHORD)) & (chord <= reach)
        ok &= ~((line[:, None] == line[None]) & (line[:, None] >= 0))
        ok &= _smaller_area(points.astype(np.float64), position, n_points) >= MIN_AREA

        for is_present, *window in obs["windows"]:
            if is_present:
                start, end = np.nonzero(ok)
                bow = piece_bow(chord[start, end], obs["next_piece"][None], reach)
                ok[start, end] = ~blocked_by_window(points[start], points[end], np.array([window]), bow)
        feasible[cell, : len(members)] = ok.any(axis=1).reshape(len(members), N_STATIONS)
    return feasible


def _smaller_area(points: np.ndarray, position: np.ndarray, n_points: int) -> np.ndarray:
    """Area of the smaller part of a cell, for a cut between every pair of points on its outline."""
    outline = np.zeros((n_points, 2))
    outline[position] = points
    following = np.roll(outline, -1, axis=0)
    cross = outline[:, 0] * following[:, 1] - outline[:, 1] * following[:, 0]
    swept = np.concatenate([[0.0], np.cumsum(cross)])  # shoelace formula, up to every point
    start, end = position[:, None], position[None]
    between = swept[end] - swept[start] + np.where(end >= start, 0.0, swept[-1])
    closing = points[None, :, 0] * points[:, None, 1] - points[None, :, 1] * points[:, None, 0]
    area = 0.5 * (between + closing)
    return np.minimum(area, 0.5 * swept[-1] - area)


def piece_bow(chord: np.ndarray, next_piece: np.ndarray, reach: np.ndarray) -> np.ndarray:
    """Upper estimate of the bow [m] of the pieces that span the given chords.

    ``next_piece`` tabulates the next piece for a range of chords, for every row or for all of them.
    """
    n_rows = next_piece.shape[1]
    table = next_piece.astype(np.float64)
    bows = np.abs(table[..., 1:]).max(axis=-1) * table[..., 0]
    bows = np.broadcast_to(bows, (len(chord), n_rows))
    row = np.clip(chord.astype(np.float64) / np.maximum(np.float64(reach), 1e-6) * n_rows, 1.0, n_rows)
    upper = np.minimum(np.floor(row), n_rows - 1).astype(np.int64)[:, None]
    bow = np.maximum(np.take_along_axis(bows, upper - 1, 1), np.take_along_axis(bows, upper, 1))[:, 0]
    factor, allowance = BOW_MARGIN
    return factor * bow + allowance


def blocked_by_window(start: np.ndarray, end: np.ndarray, window: np.ndarray, bow: np.ndarray) -> np.ndarray:
    """Whether a window blocks a piece from ``start`` to ``end`` that can bow aside by ``bow``.

    That is the case if the window, including its clearance, reaches further than the bow to both sides of the
    chord. ``window`` holds (left, bottom, right, top) for every row or for all of them.
    """
    start, end = start.astype(np.float64), end.astype(np.float64)
    chord = end - start
    squared = (chord * chord).sum(axis=-1)
    length = np.sqrt(squared)
    outline = window_outline(window.astype(np.float64)) - start[:, None]
    along = (outline * chord[:, None]).sum(axis=-1) / squared[:, None]
    left = (outline[..., 1] * chord[:, None, 0] - outline[..., 0] * chord[:, None, 1]) / length[:, None]
    left = np.where((along > 0.0) & (along < 1.0), left, 0.0)
    return np.minimum(left.max(axis=1), (-left).max(axis=1)) > bow


def window_outline(window: np.ndarray) -> np.ndarray:
    """Points on the outline of windows (n, 4), including their clearance. Returns (n, points, 2)."""
    left, bottom = window[:, 0:1] - CLEARANCE, window[:, 1:2] - CLEARANCE
    right, top = window[:, 2:3] + CLEARANCE, window[:, 3:4] + CLEARANCE
    t = np.arange(POINTS_PER_WINDOW_SIDE, dtype=window.dtype) / POINTS_PER_WINDOW_SIDE
    one = np.ones_like(t)
    x = [left + t * (right - left), right * one, right - t * (right - left), left * one]
    y = [bottom * one, bottom + t * (top - bottom), top * one, top - t * (top - bottom)]
    return np.stack([np.concatenate(x, axis=1), np.concatenate(y, axis=1)], axis=-1)
