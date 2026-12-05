"""Geometric reasoning of the agent about the next piece, for batches of observations.

Two questions are answered here: which stations can be the second end of a piece that starts at a given station, and
how well the curved piece fits between two stations. Lengths are in metres, as in the observation.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from halftimber.config import N_STATIONS
from halftimber.feasibility import MIN_AREA, MIN_CHORD, blocked_by_window, piece_bow, window_outline

TensorObs = dict[str, torch.Tensor]

MAX_ROOM = 3.0  # clearances are capped at this value
N_INTERVALS = N_STATIONS - 1


class CellOutline(NamedTuple):
    """The chosen cell of every observation, traced through the stations of its members."""

    members: torch.Tensor  # (batch, members), rows of the members, 0 where there is none
    is_member: torch.Tensor  # (batch, members)
    stations: torch.Tensor  # (batch, members, stations, 2)
    position: torch.Tensor  # (batch, members, stations), position of every station on the outline
    points: torch.Tensor  # (batch, points, 2), the outline, counter-clockwise
    n_points: torch.Tensor  # (batch, 1)

    @property
    def is_point(self) -> torch.Tensor:
        return torch.arange(self.points.shape[1]) < self.n_points


def trace_cell(obs: TensorObs, cell: torch.Tensor) -> CellOutline:
    """Trace the outline of one cell per observation."""
    batch = torch.arange(len(cell))
    members = obs["cell_members"][batch, cell].long()
    is_member = members >= 0
    members = members.clamp(min=0)
    stations = obs["stations"][batch[:, None], members]
    n_points = is_member.sum(dim=1, keepdim=True) * N_INTERVALS

    along = torch.arange(N_STATIONS)
    is_forward = obs["cell_member_forward"][batch, cell] > 0
    along = torch.where(is_forward[..., None], along, along.flip(0))
    position = torch.arange(members.shape[1])[:, None] * N_INTERVALS + along
    position = position % n_points.clamp(min=1)[..., None]

    size = members.shape[1] * N_INTERVALS
    target = torch.where(is_member[..., None], position, size).flatten(1)  # unused members go to an extra row
    points = stations.new_zeros(len(cell), size + 1, 2)
    points.scatter_(1, target[..., None].expand(-1, -1, 2), stations.flatten(1, 2))
    return CellOutline(members, is_member, stations, position, points[:, :-1], n_points)


def feasible_ends(
    obs: TensorObs, outline: CellOutline, start_member: torch.Tensor, start_station: torch.Tensor
) -> torch.Tensor:
    """Where a piece can end that starts at the given station, by (batch, member, station).

    This applies the checks of :mod:`halftimber.feasibility` and leaves out attempts that have failed before.
    """
    batch = torch.arange(len(start_member))
    start = outline.stations[batch, start_member, start_station]
    offset = outline.stations - start[:, None, None]
    chord = torch.sqrt(offset[..., 0] * offset[..., 0] + offset[..., 1] * offset[..., 1])
    reach = obs["next_branch"][:, 1]
    line = obs["member_line"][batch[:, None], outline.members]
    start_line = line[batch, start_member][:, None]

    feasible = (obs["station_open"][batch[:, None], outline.members] > 0) & outline.is_member[..., None]
    feasible &= (chord >= MIN_CHORD) & (chord <= reach[:, None, None])
    feasible &= ~((line == start_line) & (start_line >= 0))[..., None]
    feasible &= _smaller_area(outline, start, start_member, start_station) >= MIN_AREA
    feasible &= ~_blocked(obs, start, outline.stations, chord, feasible)
    return feasible


def without_failed(
    obs: TensorObs, feasible: torch.Tensor, start: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
) -> torch.Tensor:
    """Feasible ends without those that failed before from the same start (cell, member, station)."""
    failed = obs["failed"].long()
    same_start = (failed[..., :3] == torch.stack(start, dim=1)[:, None]).all(dim=-1)
    row, attempt = same_start.nonzero(as_tuple=True)
    remaining = feasible.clone()
    remaining[row, failed[row, attempt, 3], failed[row, attempt, 4]] = False
    has_remaining = remaining.flatten(1).any(dim=1)
    return torch.where(has_remaining[:, None, None], remaining, feasible)


def fit_of_piece(obs: TensorObs, outline: CellOutline, start: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
    """How the next piece fits between ``start`` and every point of ``ends`` (batch, n, 2).

    Returns (batch, n, 4): the free distance to the left and to the right of the straight line between the points,
    and the smallest distance between the curved piece and the cell for either bow side (negative if it does not fit).
    """
    offset = ends - start[:, None]
    chord = torch.sqrt((offset * offset).sum(dim=-1)).clamp(min=1e-6)
    direction = offset / chord[..., None]
    shape = _piece_shape(obs, chord)

    along, left = _relative_position(outline.points, start, direction, chord)
    is_beside = (along > 0.02) & (along < 0.98) & outline.is_point[:, None]
    bow = _interpolate(shape, along)
    side = torch.sign(left)

    def smallest(distance: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return torch.where(condition, distance, MAX_ROOM).amin(dim=-1).clamp(max=MAX_ROOM)

    room_left = smallest(left, is_beside & (left > 0))
    room_right = smallest(-left, is_beside & (left < 0))
    margins = [smallest(left.abs() - side * flip * bow, is_beside) for flip in (1, -1)]

    if obs["windows"][..., 0].any():
        # The piece has to pass every window on one side.
        windows = obs["windows"].flatten(0, 1)[:, 1:]
        points = torch.from_numpy(window_outline(windows.numpy())).unflatten(0, obs["windows"].shape[:2])
        n_windows, n_points = points.shape[1:3]
        along, left = _relative_position(points.flatten(1, 2), start, direction, chord)
        is_present = (obs["windows"][..., 0] > 0).repeat_interleave(n_points, dim=1)
        is_beside = (along > 0) & (along < 1) & is_present[:, None]
        bow = _interpolate(shape, along)
        room_left = torch.minimum(room_left, smallest(left, is_beside & (left > 0)))
        room_right = torch.minimum(room_right, smallest(-left, is_beside & (left < 0)))
        for i, flip in enumerate((1, -1)):
            distance = flip * bow - left  # of the piece to the left of every point
            passes_left, passes_right = (
                torch.where(is_beside, d, 1e9).unflatten(-1, (n_windows, n_points)).amin(dim=-1)
                for d in (distance, -distance)
            )
            margin = torch.maximum(passes_left, passes_right).amin(dim=-1)
            margins[i] = torch.minimum(margins[i], margin)
    return torch.stack([room_left, room_right, *margins], dim=-1)


# ----------------------------------------------------------------------------------------------------------


def _smaller_area(
    outline: CellOutline, start: torch.Tensor, start_member: torch.Tensor, start_station: torch.Tensor
) -> torch.Tensor:
    """Area of the smaller part of the cell, for a cut from the start to every station."""
    batch = torch.arange(len(start))
    points, start, end = outline.points.double(), start.double()[:, None, None], outline.stations.double()
    following = (torch.arange(points.shape[1]) + 1) % outline.n_points.clamp(min=1)
    following = points.gather(1, following[..., None].expand(-1, -1, 2))
    cross = points[..., 0] * following[..., 1] - points[..., 1] * following[..., 0]
    cross = torch.where(outline.is_point, cross, 0.0)
    swept = torch.cat([cross.new_zeros(len(cross), 1), cross.cumsum(dim=1)], dim=1)  # shoelace formula
    total = swept[:, -1][:, None, None]

    start_position = outline.position[batch, start_member, start_station][:, None, None]
    swept_end = swept.gather(1, outline.position.flatten(1)).view_as(outline.position)
    swept_start = swept.gather(1, start_position[:, 0])[..., None]
    between = swept_end - swept_start + torch.where(outline.position >= start_position, 0.0, total)
    closing = end[..., 0] * start[..., 1] - end[..., 1] * start[..., 0]
    area = 0.5 * (between + closing)
    return torch.minimum(area, 0.5 * total - area)


def _blocked(
    obs: TensorObs, start: torch.Tensor, ends: torch.Tensor, chord: torch.Tensor, candidates: torch.Tensor
) -> torch.Tensor:
    """Whether a window blocks the way from the start to the candidate ends."""
    blocked = torch.zeros_like(candidates)
    for window in obs["windows"].unbind(dim=1):
        index = (candidates & ~blocked & (window[:, 0] > 0)[:, None, None]).nonzero(as_tuple=True)
        row = index[0]
        if len(row):
            bow = piece_bow(chord[index].numpy(), obs["next_piece"][row].numpy(), obs["next_branch"][row, 1].numpy())
            is_blocked = blocked_by_window(start[row].numpy(), ends[index].numpy(), window[row, 1:].numpy(), bow)
            blocked[index] = torch.from_numpy(is_blocked)
    return blocked


def _piece_shape(obs: TensorObs, chord: torch.Tensor) -> torch.Tensor:
    """Offsets of the next piece from its chord, at evenly spaced points including both ends."""
    table = obs["next_piece"]
    n_rows, width = table.shape[1:]
    row = (chord / obs["next_branch"][:, 1:].clamp(min=1e-6) * n_rows).clamp(1.0, float(n_rows))
    lower = row.floor().clamp(max=n_rows - 1).long()
    weight = (row - lower)[..., None]
    index = lower[..., None].expand(-1, -1, width)
    offsets = table.gather(1, index - 1) * (1.0 - weight) + table.gather(1, index) * weight
    return torch.nn.functional.pad(offsets[..., 1:] * chord[..., None], (1, 1))


def _interpolate(shape: torch.Tensor, along: torch.Tensor) -> torch.Tensor:
    """Offsets of a piece at fractions ``along`` of its chord."""
    n_intervals = shape.shape[-1] - 1
    position = along.clamp(0.0, 1.0) * n_intervals
    lower = position.floor().clamp(max=n_intervals - 1).long()
    weight = position - lower
    return shape.gather(2, lower) * (1.0 - weight) + shape.gather(2, lower + 1) * weight


def _relative_position(
    points: torch.Tensor, start: torch.Tensor, direction: torch.Tensor, chord: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Position of points relative to every chord: the fraction along it, and the distance to its left."""
    relative = (points - start[:, None])[:, None]
    normal = torch.stack([-direction[..., 1], direction[..., 0]], dim=-1)
    along = (relative * direction[:, :, None]).sum(dim=-1) / chord[..., None]
    left = (relative * normal[:, :, None]).sum(dim=-1)
    return along, left
