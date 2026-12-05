"""The design task as a Gymnasium environment: bracing a frame with the branches of a stock, one at a time."""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from shapely import LineString, Polygon, box

from halftimber import config, reward
from halftimber.config import MAX_ATTEMPTS, MAX_BRACES, MAX_STEPS, N_STATIONS
from halftimber.geometry import Branch, cut_piece, runs_inside, split_cell
from halftimber.layout import Layout, sample_layout
from halftimber.observation import MAX_CELL_MEMBERS, MAX_CELLS, Observation, WallEncoder, observation_space
from halftimber.stock import StockGenerator
from halftimber.structure import WallAnalysis, analyse_wall
from halftimber.wall_graph import N_FRAME_SIDES, Station, WallGraph

STOP = MAX_CELLS  # chosen instead of a cell to finish the wall
STOP_ACTION = np.array([STOP, 0, 0, 0, 0, 0])


@dataclass(frozen=True)
class Placement:
    """A piece that fits between two stations on the boundary of a cell."""

    cell: int
    start: Station
    end: Station
    piece: LineString
    offcut: np.ndarray | None


class WallEnv(gym.Env):
    """Bracing a half-timber frame.

    The stock is used from the longest branch to the shortest. In every step, the agent either places the next
    branch or stops. An action consists of six indices:

    1. the cell to divide, or ``STOP``,
    2. the member on the boundary of this cell where the piece starts, counted counter-clockwise,
    3. the station on this member,
    4. and 5. the member and the station where the piece ends, and
    6. the side to which the piece bows.

    The piece is cut from the base of the branch, to the exact length. What remains returns to the stock if it is
    long enough. A branch is discarded after four failed attempts, or if it cannot be placed anywhere.
    """

    metadata = {"render_modes": []}

    def __init__(self, generator: StockGenerator | None = None, window_odds: tuple[float, ...] = (0.3, 0.4, 0.3)):
        """Create an environment.

        ``generator`` and ``window_odds`` (the odds of 0, 1 and 2 windows) are used to draw a new stock and a new
        layout for every episode, unless they are given to :meth:`reset`.
        """
        self.generator, self.window_odds = generator, window_odds
        self.observation_space = observation_space()
        self.action_space = spaces.MultiDiscrete(
            [MAX_CELLS + 1, MAX_CELL_MEMBERS, N_STATIONS, MAX_CELL_MEMBERS, N_STATIONS, 2]
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[Observation, dict]:
        """Start a new wall. ``options`` can contain the ``layout`` and the ``stock`` (a list of branches)."""
        super().reset(seed=seed)
        options = options or {}
        self.layout: Layout = options.get("layout") or sample_layout(self.np_random, self.window_odds)
        stock = options.get("stock") or self.generator.sample(self.np_random)
        self.stock: list[Branch] = sorted(stock, key=lambda branch: branch.chord, reverse=True)
        self.graph = WallGraph(self.layout.width, self.layout.height)
        self.braces: list[LineString] = []
        self.sources: list[Branch] = []  # the branch or offcut from which every brace was cut
        self.analysis: WallAnalysis | None = None
        self.n_steps = 0
        self._failed: list[tuple[int, ...]] = []  # attempts with the next branch
        self._potential = 0.0
        self._encoder = WallEncoder(self.layout, self.graph, self.analysis)
        self._discard_unplaceable_branches()
        return self._observe(), self._info()

    def step(self, action: np.ndarray) -> tuple[Observation, float, bool, bool, dict]:
        """Place the next branch, or stop."""
        action = tuple(int(index) for index in action)
        self.n_steps += 1
        stops = action[0] == STOP or not self.stock
        step_reward = 0.0 if stops else self._attempt(action)

        is_finished = stops or not self.stock or len(self.braces) == MAX_BRACES or self.n_steps == MAX_STEPS
        potential = 0.0 if is_finished or self.analysis is None else reward.potential(self.analysis.limit_ratio)
        step_reward += reward.DISCOUNT * potential - self._potential
        self._potential = potential
        if is_finished:
            step_reward += self._final_reward()
        return self._observe(), step_reward, is_finished, False, self._info()

    @property
    def passes(self) -> bool:
        """Whether the wall meets all structural requirements."""
        return self.analysis is not None and self.analysis.passes

    @property
    def timber(self) -> float:
        """Total length of the braces."""
        return sum(brace.length for brace in self.braces)

    def find_placement(self, action: tuple[int, ...]) -> Placement | None:
        """The placement described by an action, or ``None`` if the piece does not fit."""
        cell_row, start_member, start_station, end_member, end_station, flip = action
        if cell_row >= len(self._encoder.cells):
            return None
        cell = self._encoder.cells[cell_row]
        if max(start_member, end_member) >= len(cell.boundary):
            return None
        start = cell.boundary[start_member][0], start_station
        end = cell.boundary[end_member][0], end_station
        if not (self._is_open(start) and self._is_open(end)):
            return None
        start_point, end_point = self._point(start), self._point(end)
        if np.hypot(*(end_point - start_point)) <= config.NODE_TOLERANCE:
            return None
        cut = cut_piece(self.stock[0], start_point, end_point, bool(flip))
        if cut is None or not self._fits(cut[0], cell.polygon):
            return None
        return Placement(self._encoder.cell_ids[cell_row], start, end, *cut)

    def discard_next_branch(self) -> None:
        """Remove the next branch from the stock."""
        self.stock.pop(0)
        self._failed = []

    # ------------------------------------------------------------------------------------------------------

    def _attempt(self, action: tuple[int, ...]) -> float:
        """Place the next branch if it fits, and return the immediate reward."""
        *chord, flip = action
        # If the piece only fits when it bows to the other side, it is placed that way.
        placement = self.find_placement(action) or self.find_placement((*chord, 1 - flip))
        if placement:
            self._place(placement)
        else:
            self._failed.append(tuple(chord))
            if len(self._failed) == MAX_ATTEMPTS:
                self.discard_next_branch()
        self._discard_unplaceable_branches()
        return 0.0 if placement else reward.INVALID_PLACEMENT

    def _place(self, placement: Placement) -> None:
        branch = self.stock[0]
        coords = np.array(placement.piece.coords)
        source = N_FRAME_SIDES + len(self.braces)
        self.graph.place_brace(placement.cell, placement.start, placement.end, coords, source)
        self.braces.append(placement.piece)
        self.sources.append(branch)
        self.discard_next_branch()
        self._return_offcut(branch, placement.offcut)
        self.analysis = analyse_wall(self.layout.width, self.layout.height, self.braces)
        self._encoder = WallEncoder(self.layout, self.graph, self.analysis)

    def _return_offcut(self, branch: Branch, coords: np.ndarray | None) -> None:
        if coords is None or LineString(coords).length < config.MIN_PIECE_LENGTH:
            return
        offcut = Branch.from_points(coords, branch.source, is_offcut=True)
        position = next((i for i, other in enumerate(self.stock) if offcut.chord >= other.chord), len(self.stock))
        self.stock.insert(position, offcut)

    def _discard_unplaceable_branches(self) -> None:
        while self.stock and not self._encoder.feasible_stations(self.stock[0]).any():
            self.discard_next_branch()

    def _fits(self, piece: LineString, cell: Polygon) -> bool:
        """Whether a piece stays inside a cell and clear of the windows, and leaves large enough parts."""
        if piece.length < config.MIN_PIECE_LENGTH or not runs_inside(piece, cell):
            return False
        if any(piece.distance(box(*window)) < config.WINDOW_CLEARANCE for window in self.layout.windows):
            return False
        parts = split_cell(cell, piece)
        return parts is not None and min(part.area for part in parts) >= config.MIN_CELL_AREA

    def _is_open(self, station: Station) -> bool:
        member, index = station
        return bool(self._encoder.open_stations[member][index])

    def _point(self, station: Station) -> np.ndarray:
        member, index = station
        return self.graph.members[member].stations[index]

    def _final_reward(self) -> float:
        if self.analysis is None:
            return reward.EMPTY_WALL
        reference = reward.reference_length(self.layout.width, self.layout.height)
        return reward.final_reward(self.analysis.limit_ratio, self.analysis.utilisation, self.timber, reference)

    def _observe(self) -> Observation:
        return self._encoder.observe(self.stock, self._failed, self.n_steps, len(self.braces), self.timber)

    def _info(self) -> dict:
        return {"passes": self.passes, "timber": self.timber, "n_braces": len(self.braces)}
