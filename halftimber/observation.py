"""What the agent observes: the wall as a graph, the stock, and the results of the structural analysis.

Joints, members, cells and branches are the rows of fixed-size arrays. The sizes are the largest that 25 braces can
produce; unused rows are zero and masked. ``docs/implementation.md`` lists every feature.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np
import shapely
from gymnasium import spaces

from halftimber.config import (
    BENDING_STRENGTH,
    MAX_ATTEMPTS,
    MAX_BRACES,
    N_STATIONS,
    SAG_LIMIT,
    SWAY_LIMIT,
)
from halftimber.feasibility import feasible_stations
from halftimber.geometry import PIECE_CHORDS, PIECE_FRACTIONS, Branch
from halftimber.layout import MAX_WINDOWS, Layout
from halftimber.reward import DISPLACEMENT_LIMIT, reference_length
from halftimber.structure import WallAnalysis
from halftimber.wall_graph import WallGraph

# Every brace adds at most two joints, three members and one cell.
MAX_JOINTS = 4 + 2 * MAX_BRACES
MAX_MEMBERS = 4 + 3 * MAX_BRACES
MAX_CELLS = 1 + MAX_BRACES
MAX_CELL_MEMBERS = 32
MAX_BRANCHES = 32

JOINT_FEATURES = 12
MEMBER_FEATURES = 27
CELL_FEATURES = 11
BRANCH_FEATURES = 20
STATION_FEATURES = 4
CONTEXT_FEATURES = 20
WINDOW_FEATURES = 5

FEATURE_LIMIT = 10.0
DISPLACEMENT_SCALE = 30.0  # mm
FORCE_SCALE = 20_000.0  # N

Observation = dict[str, np.ndarray]


def observation_space() -> spaces.Dict:
    """Space of the observations. Indices are -1 where there is nothing to refer to."""

    def features(*shape: int) -> spaces.Box:
        return spaces.Box(-FEATURE_LIMIT, FEATURE_LIMIT, shape, np.float32)

    def flags(*shape: int) -> spaces.Box:
        return spaces.Box(0, 1, shape, np.uint8)

    def indices(*shape: int) -> spaces.Box:
        return spaces.Box(-1, MAX_MEMBERS, shape, np.int16)

    return spaces.Dict(
        {
            "joints": features(MAX_JOINTS, JOINT_FEATURES),
            "joint_mask": flags(MAX_JOINTS),
            "members": features(MAX_MEMBERS, MEMBER_FEATURES),
            "member_mask": flags(MAX_MEMBERS),
            "member_joints": indices(MAX_MEMBERS, 2),
            "member_line": indices(MAX_MEMBERS),  # members on the same straight piece of timber share a number
            "stations": features(MAX_MEMBERS, N_STATIONS, 2),
            "station_open": flags(MAX_MEMBERS, N_STATIONS),
            "station_features": features(MAX_MEMBERS, N_STATIONS, STATION_FEATURES),
            "cells": features(MAX_CELLS, CELL_FEATURES),
            "cell_mask": flags(MAX_CELLS),
            "cell_members": indices(MAX_CELLS, MAX_CELL_MEMBERS),
            "cell_member_forward": flags(MAX_CELLS, MAX_CELL_MEMBERS),
            "cell_stations_feasible": flags(MAX_CELLS, MAX_CELL_MEMBERS, N_STATIONS),
            "branches": features(MAX_BRANCHES, BRANCH_FEATURES),
            "branch_mask": flags(MAX_BRANCHES),
            "next_branch": features(2),
            "next_piece": features(PIECE_CHORDS, 1 + len(PIECE_FRACTIONS)),
            "failed": indices(MAX_ATTEMPTS, 5),
            "windows": features(MAX_WINDOWS, WINDOW_FEATURES),
            "context": features(CONTEXT_FEATURES),
        }
    )


class WallEncoder:
    """Encodes the current state of a wall. A new one is needed after every placed brace."""

    def __init__(self, layout: Layout, graph: WallGraph, analysis: WallAnalysis | None):
        self.layout, self.analysis = layout, analysis
        self.joints = graph.joints
        self.member_ids, self.members = list(graph.members), list(graph.members.values())
        self.cell_ids, self.cells = list(graph.cells), list(graph.cells.values())
        self.open_stations = {member: graph.open_stations(member) for member in graph.members}
        self._wall = {
            **self._encode_joints(),
            **self._encode_members(),
            **self._encode_stations(),
            **self._encode_cells(),
            "windows": self._encode_windows(),
        }
        self._feasible: dict[Branch | None, np.ndarray] = {}

    def feasible_stations(self, branch: Branch | None) -> np.ndarray:
        """Stations, by (cell, member, station), where a placement of this branch can start or end."""
        if branch not in self._feasible:
            self._feasible = {branch: feasible_stations({**self._wall, **_encode_next_branch(branch)})}
        return self._feasible[branch]

    def observe(
        self, stock: list[Branch], failed: list[tuple[int, ...]], n_steps: int, n_braces: int, timber: float
    ) -> Observation:
        """The complete observation, given the stock and how far the episode has come."""
        next_branch = stock[0] if stock else None
        failed_chords = np.full((MAX_ATTEMPTS, 5), -1, dtype=np.int16)
        failed_chords[: len(failed)] = np.reshape(failed, (-1, 5))
        return {
            **self._wall,
            **_encode_stock(stock),
            **_encode_next_branch(next_branch),
            "cell_stations_feasible": self.feasible_stations(next_branch),
            "failed": failed_chords,
            "context": self._encode_context(stock, len(failed), n_steps, n_braces, timber),
        }

    # ------------------------------------------------------------------------------------------------------
    # Wall
    # ------------------------------------------------------------------------------------------------------

    def _encode_joints(self) -> Observation:
        width, height, n = self.layout.width, self.layout.height, len(self.joints)
        features = np.zeros((MAX_JOINTS, JOINT_FEATURES), dtype=np.float32)
        for row, joint in enumerate(self.joints):
            is_support = joint.is_corner and joint.y == 0.0
            is_top_corner = joint.is_corner and joint.y == height
            features[row, :6] = [
                joint.x / width, joint.y / height, joint.is_corner, is_support, is_top_corner, joint.is_on_frame,
            ]  # fmt: skip
            features[row, 10:] = joint.x / 1e3, joint.y / 1e3
        if self.analysis:
            nodes = self.analysis.model.nodes
            positions = np.array([(joint.x, joint.y) for joint in self.joints])
            nearest = np.linalg.norm(nodes - positions[:, None], axis=-1).argmin(axis=1)
            from_left, from_right = (case.displacements[nearest] for case in self.analysis.cases)
            largest = np.maximum(np.hypot(*from_left.T), np.hypot(*from_right.T))
            features[:n, 6] = largest / DISPLACEMENT_SCALE
            features[:n, 7:9] = from_left / DISPLACEMENT_SCALE
            features[:n, 9] = 1.0
        return {"joints": _clip(features), "joint_mask": _mask(n, MAX_JOINTS)}

    def _encode_members(self) -> Observation:
        n = len(self.members)
        features = np.zeros((MAX_MEMBERS, MEMBER_FEATURES), dtype=np.float32)
        joints = np.full((MAX_MEMBERS, 2), -1, dtype=np.int16)
        line = np.full(MAX_MEMBERS, -1, dtype=np.int16)
        for row, member in enumerate(self.members):
            middle = member.stations[N_STATIONS // 2]
            direction = (member.coords[-1] - member.coords[0]) / member.chord
            position = middle[0] / self.layout.width, middle[1] / self.layout.height
            features[row, :5] = [member.chord / 5e3, *direction, *position]
            features[row, 5:20] = member.station_offsets / member.chord
            features[row, 20:23] = [member.is_frame, *(middle / 1e3)]
            joints[row] = member.start, member.end
            line[row] = member.source if member.is_straight else -1
        if self.analysis:
            features[:n, 23:] = self._member_results()
        return {
            "members": _clip(features),
            "member_mask": _mask(n, MAX_MEMBERS),
            "member_joints": joints,
            "member_line": line,
        }

    def _encode_stations(self) -> Observation:
        n = len(self.members)
        stations = np.zeros((MAX_MEMBERS, N_STATIONS, 2), dtype=np.float32)
        is_open = np.zeros((MAX_MEMBERS, N_STATIONS), dtype=np.uint8)
        features = np.zeros((MAX_MEMBERS, N_STATIONS, STATION_FEATURES), dtype=np.float32)
        stations[:n] = [member.stations / 1e3 for member in self.members]
        is_open[:n] = list(self.open_stations.values())
        if self.analysis:
            features[:n] = [self._station_results(row) for row in range(n)]
        return {"stations": stations, "station_open": is_open, "station_features": features}

    def _encode_cells(self) -> Observation:
        width, height, n = self.layout.width, self.layout.height, len(self.cells)
        features = np.zeros((MAX_CELLS, CELL_FEATURES), dtype=np.float32)
        members = np.full((MAX_CELLS, MAX_CELL_MEMBERS), -1, dtype=np.int16)
        forward = np.zeros((MAX_CELLS, MAX_CELL_MEMBERS), dtype=np.uint8)
        row_of_member = {member: row for row, member in enumerate(self.member_ids)}
        for row, cell in enumerate(self.cells):
            polygon, size = cell.polygon, len(cell.boundary)
            x, y = polygon.centroid.x, polygon.centroid.y
            left, bottom, right, top = polygon.bounds
            short, long = sorted((right - left, top - bottom))
            window_areas = [
                (x1 - x0) * (y1 - y0)
                for x0, y0, x1, y1 in self.layout.windows
                if polygon.contains(shapely.Point((x0 + x1) / 2, (y0 + y1) / 2))
            ]
            features[row] = [
                polygon.area / (width * height), polygon.length / (2.0 * (width + height)), x / width, y / height,
                size / 10.0, short / long, polygon.area / 1e7, x / 1e3, y / 1e3,
                len(window_areas), sum(window_areas) / polygon.area,
            ]  # fmt: skip
            members[row, :size] = [row_of_member[member] for member, _ in cell.boundary]
            forward[row, :size] = [is_forward for _, is_forward in cell.boundary]
        return {
            "cells": features,
            "cell_mask": _mask(n, MAX_CELLS),
            "cell_members": members,
            "cell_member_forward": forward,
        }

    def _encode_windows(self) -> np.ndarray:
        features = np.zeros((MAX_WINDOWS, WINDOW_FEATURES), dtype=np.float32)
        for row, window in enumerate(self.layout.windows):
            features[row] = [1.0, *(side / 1e3 for side in window)]
        return features

    def _encode_context(
        self, stock: list[Branch], n_failed: int, n_steps: int, n_braces: int, timber: float
    ) -> np.ndarray:
        width, height, analysis = self.layout.width, self.layout.height, self.analysis
        chords = np.array([branch.chord for branch in stock])
        overall, ratios, passes = [0.0, 0.0, 0.0], [0.0] * 4, False
        if analysis:
            displacement = DISPLACEMENT_LIMIT * analysis.limit_ratio / DISPLACEMENT_SCALE
            overall = [min(displacement, 5.0), min(analysis.utilisation, 5.0), 1.0]
            ratios = [analysis.sway_ratio, analysis.sag_ratio, analysis.brace_ratio, analysis.limit_ratio]
            passes = analysis.passes
        return np.array(
            [
                n_steps / MAX_BRACES, n_braces / MAX_BRACES, *overall, n_failed / (MAX_ATTEMPTS - 1),
                timber / reference_length(width, height),
                min(len(stock) / 60.0, 2.0), min((chords > 2e3).sum() / 20.0, 2.0), min(chords.sum() / 1e5, 2.0),
                len(stock) > 0,
                width / 4e3, height / 3e3, height * SWAY_LIMIT / 10.0, width * SAG_LIMIT / 10.0,
                *(min(ratio, 5.0) for ratio in ratios), passes,
            ],
            dtype=np.float32,
        )  # fmt: skip

    # ------------------------------------------------------------------------------------------------------
    # Results of the structural analysis
    # ------------------------------------------------------------------------------------------------------

    def _member_results(self) -> np.ndarray:
        """For every member: utilisation, largest axial force for either wind direction, and a flag."""
        from_left, from_right = self.analysis.cases
        utilisation = np.maximum(from_left.utilisations, from_right.utilisations)
        results = np.zeros((len(self.members), 4))
        results[:, 3] = 1.0
        for row, elements in enumerate(self._elements):
            results[row, 0] = utilisation[elements].max()
            for column, case in enumerate((from_left, from_right), start=1):
                forces = case.compression[elements]
                results[row, column] = forces[np.abs(forces).argmax()] / FORCE_SCALE
        return results

    def _station_results(self, row: int) -> np.ndarray:
        """At every station of a member: displacement, bending, and axial force for either wind direction."""
        model, elements = self.analysis.model, self._elements[row]
        starts, vectors = model.nodes[model.starts[elements]], model.vectors[elements]
        offset = self.members[row].stations[:, None] - starts
        t = np.clip((offset * vectors).sum(axis=-1) / (vectors * vectors).sum(axis=-1), 0.0, 1.0)
        closest = np.linalg.norm(offset - t[..., None] * vectors, axis=-1).argmin(axis=1)
        element, t = elements[closest], t[np.arange(N_STATIONS), closest]

        displacement, bending, axial = [], [], []
        for case in self.analysis.cases:
            start, end = case.displacements[model.starts[element]], case.displacements[model.ends[element]]
            moved = (1.0 - t)[:, None] * start + t[:, None] * end
            moment = case.moment_at(element, t * model.lengths[element])
            stress = np.abs(moment) / model.section_values("section_modulus")[element]
            displacement.append(np.hypot(*moved.T))
            bending.append(stress / BENDING_STRENGTH)
            axial.append(case.compression[element] / FORCE_SCALE)
        return np.column_stack(
            [
                np.log1p(np.maximum(*displacement)) / np.log1p(500.0),
                np.minimum(np.maximum(*bending), 3.0),
                *np.clip(axial, -5.0, 5.0),
            ]
        )

    @cached_property
    def _elements(self) -> list[np.ndarray]:
        """Elements of the structural model that lie on every member."""
        model = self.analysis.model
        lines = np.array([shapely.LineString(member.coords) for member in self.members])
        middles = shapely.points((model.nodes[model.starts] + model.nodes[model.ends]) / 2)
        sources = np.array([member.source for member in self.members])
        member, element = np.nonzero(sources[:, None] == model.sources)
        distance = np.full((len(lines), len(middles)), np.inf)
        distance[member, element] = shapely.distance(lines[member], middles[element])
        closest = distance.argmin(axis=0)
        return [np.flatnonzero(closest == row) for row in range(len(lines))]


def _encode_stock(stock: list[Branch]) -> Observation:
    features = np.zeros((MAX_BRANCHES, BRANCH_FEATURES), dtype=np.float32)
    for row, branch in enumerate(stock[:MAX_BRANCHES]):
        features[row, 0] = branch.chord / 7e3
        features[row, 1:16] = branch.station_offsets / branch.chord
        features[row, 16:] = [branch.relative_bow, row == 0, row / MAX_BRANCHES, branch.is_offcut]
    return {"branches": _clip(features), "branch_mask": _mask(min(len(stock), MAX_BRANCHES), MAX_BRANCHES)}


def _encode_next_branch(branch: Branch | None) -> Observation:
    if branch is None:
        empty = np.zeros((PIECE_CHORDS, 1 + len(PIECE_FRACTIONS)), dtype=np.float32)
        return {"next_branch": np.zeros(2, dtype=np.float32), "next_piece": empty}
    return {
        "next_branch": np.array([1.0, branch.reach / 1e3], dtype=np.float32),
        "next_piece": branch.pieces.astype(np.float32),
    }


def _clip(features: np.ndarray) -> np.ndarray:
    return np.clip(features, -FEATURE_LIMIT, FEATURE_LIMIT)


def _mask(n: int, size: int) -> np.ndarray:
    """Flags that are set for the first n rows."""
    return (np.arange(size) < n).astype(np.uint8)
