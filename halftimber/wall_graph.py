"""The wall as a planar graph of joints, members and cells.

A *member* is a stretch of timber between two joints: initially the four sides of the frame, later also the
braces. Members end at *joints* and enclose *cells*. Placing a brace splits the members it lands on and divides
one cell into two.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise

import numpy as np
from shapely import Polygon

from halftimber.config import JOINT_CLEARANCE, N_STATIONS, NODE_TOLERANCE
from halftimber.geometry import arc_lengths, offsets_from_chord, points_along

# Every member belongs to a piece of timber, its source: the four sides of the frame come first, then the braces.
BOTTOM, RIGHT, TOP, LEFT = range(4)
N_FRAME_SIDES = 4

STRAIGHTNESS_TOLERANCE = 1.0

Station = tuple[int, int]  # member id, index of the connection point on it
Boundary = list[tuple[int, bool]]  # member ids, and whether each is followed from its first joint to its second


@dataclass(frozen=True)
class Joint:
    x: float
    y: float
    is_corner: bool
    is_on_frame: bool


@dataclass(eq=False)
class Member:
    """Timber between two joints, stored from left to right (or upwards if vertical)."""

    start: int  # joint indices
    end: int
    coords: np.ndarray
    source: int

    @property
    def is_frame(self) -> bool:
        return self.source < N_FRAME_SIDES

    @cached_property
    def stations(self) -> np.ndarray:
        """Connection points, evenly spaced along the member and including its two joints."""
        return points_along(self.coords, N_STATIONS - 1)

    @cached_property
    def chord(self) -> float:
        return float(np.hypot(*(self.coords[-1] - self.coords[0])))

    @cached_property
    def station_offsets(self) -> np.ndarray:
        """Offsets from the chord at the stations between the joints."""
        return offsets_from_chord(self.stations[1:-1], self.coords[0], self.coords[-1])

    @cached_property
    def is_straight(self) -> bool:
        offsets = offsets_from_chord(self.coords, self.coords[0], self.coords[-1])
        return bool(np.abs(offsets).max() < STRAIGHTNESS_TOLERANCE)


@dataclass(eq=False)
class Cell:
    """An area enclosed by members, which are listed counter-clockwise."""

    boundary: Boundary
    polygon: Polygon


class WallGraph:
    """Joints, members and cells of a wall. Split members and cells are replaced by their parts."""

    def __init__(self, width: float, height: float):
        corners = [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)]
        self.joints = [Joint(x, y, is_corner=True, is_on_frame=True) for x, y in corners]
        self.members: dict[int, Member] = {}
        self.cells: dict[int, Cell] = {}
        self._next_id = 0

        sides = [
            self._add_member(start, end, np.array([corners[start], corners[end]]), source=side)
            for side, start, end in ((BOTTOM, 0, 1), (RIGHT, 1, 2), (TOP, 3, 2), (LEFT, 0, 3))
        ]
        self._add_cell(list(zip(sides, (True, True, False, False))))

    def place_brace(self, cell: int, start: Station, end: Station, coords: np.ndarray, source: int) -> None:
        """Add a brace that divides a cell, from one station on its boundary to another."""
        first, last = self._joints_at(start, end)
        brace = self._add_member(first, last, coords, source)
        runs_forward = self.members[brace].start == first

        boundary = self.cells.pop(cell).boundary
        corners = [self._first_joint(*step) for step in boundary]
        i, j = corners.index(first), corners.index(last)
        self._add_cell([*_stretch(boundary, i, j), (brace, not runs_forward)])
        self._add_cell([*_stretch(boundary, j, i), (brace, runs_forward)])

    def open_stations(self, member: int) -> np.ndarray:
        """Stations where a brace may end: the member's joints, and points far enough from every joint."""
        joints = np.array([(joint.x, joint.y) for joint in self.joints])
        stations = self.members[member].stations
        distances = np.linalg.norm(stations[:, None] - joints[None], axis=-1).min(axis=1)
        is_open = distances >= JOINT_CLEARANCE
        is_open[[0, -1]] = True
        return is_open

    # ---------------------------------------------------------------------------------------------------

    def _joints_at(self, *stations: Station) -> list[int]:
        """Joints at the given stations. Members are split where there is no joint yet."""
        joints: list[int | None] = []
        cuts: dict[int, list[tuple[int, int]]] = {}
        for member_id, k in stations:
            member = self.members[member_id]
            if k == 0:
                joints.append(member.start)
            elif k == N_STATIONS - 1:
                joints.append(member.end)
            else:
                joints.append(None)
                cuts.setdefault(member_id, []).append((k, len(joints) - 1))
        for member_id, positions in cuts.items():
            member = self.members[member_id]
            new_joints = []
            for k, position in positions:
                x, y = member.stations[k]
                joints[position] = len(self.joints)
                new_joints.append((k, len(self.joints)))
                self.joints.append(Joint(float(x), float(y), is_corner=False, is_on_frame=member.is_frame))
            self._split_member(member_id, sorted(new_joints))
        return joints

    def _split_member(self, member_id: int, cuts: list[tuple[int, int]]) -> None:
        """Replace a member by its parts between the given (station, joint) pairs."""
        member = self.members.pop(member_id)
        arc = arc_lengths(member.coords)
        marks = [
            (0.0, member.start, member.coords[0]),
            *((arc[-1] * k / (N_STATIONS - 1), joint, member.stations[k]) for k, joint in cuts),
            (arc[-1], member.end, member.coords[-1]),
        ]
        parts = []
        for (from_arc, start, first), (to_arc, end, last) in pairwise(marks):
            between = (arc > from_arc + NODE_TOLERANCE) & (arc < to_arc - NODE_TOLERANCE)
            coords = np.vstack([first, member.coords[between], last])
            parts.append((self._add_member(start, end, coords, member.source), start, end))

        for cell in self.cells.values():
            if not any(m == member_id for m, _ in cell.boundary):
                continue
            boundary: Boundary = []
            for m, forward in cell.boundary:
                if m != member_id:
                    boundary.append((m, forward))
                elif forward:
                    boundary += [(part, self.members[part].start == start) for part, start, _ in parts]
                else:
                    boundary += [(part, self.members[part].start == end) for part, _, end in reversed(parts)]
            cell.boundary = boundary
            cell.polygon = self._polygon(boundary)

    def _add_member(self, start: int, end: int, coords: np.ndarray, source: int) -> int:
        (x0, y0), (x1, y1) = coords[0], coords[-1]
        if x0 > x1 + 1e-6 or (abs(x1 - x0) <= 1e-6 and y0 > y1):
            start, end, coords = end, start, coords[::-1].copy()
        return self._add(self.members, Member(start, end, coords, source))

    def _add_cell(self, boundary: Boundary) -> int:
        return self._add(self.cells, Cell(boundary, self._polygon(boundary)))

    def _add(self, items: dict, item: Member | Cell) -> int:
        item_id = self._next_id
        self._next_id += 1
        items[item_id] = item
        return item_id

    def _first_joint(self, member: int, forward: bool) -> int:
        return self.members[member].start if forward else self.members[member].end

    def _polygon(self, boundary: Boundary) -> Polygon:
        outline = []
        for member, forward in boundary:
            coords = self.members[member].coords
            outline.extend((coords if forward else coords[::-1])[:-1])
        return Polygon(outline)


def _stretch(boundary: Boundary, start: int, stop: int) -> Boundary:
    """Part of a closed boundary, from one position up to another."""
    return boundary[start:stop] if start < stop else boundary[start:] + boundary[:stop]
