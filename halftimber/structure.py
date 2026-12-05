"""Structural analysis of a braced frame, and the limits it has to meet.

The wall is a 2D frame of Euler-Bernoulli beams, solved by linear static analysis in OpenSeesPy (Zhu et al., 2018).
Braces follow their polylines. All timber joints are rotational springs: both ends of every brace, and the posts where
they meet the top beam and the sill, which run through the corners. The sill is pinned at both ends.

Gravity acts on the top beam and wind on both posts. The wall is analysed for wind from the left and from the
right, and the worse of the two counts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise

import numpy as np
import openseespy.opensees as ops
from shapely import LineString

from halftimber import config
from halftimber.geometry import arc_lengths
from halftimber.wall_graph import BOTTOM, LEFT, N_FRAME_SIDES, RIGHT, TOP

BUCKLING_IMPERFECTION = 0.2  # solid timber, EN 1995-1-1, 6.3.2


@dataclass(frozen=True)
class Element:
    start: int  # node indices
    end: int
    source: int  # frame side, or N_FRAME_SIDES + index of the brace
    spring_at_start: bool = False
    spring_at_end: bool = False


class Model:
    """Nodes and beam elements of a frame and its braces."""

    def __init__(self, width: float, height: float, braces: list[LineString]):
        self.width, self.height = width, height
        self._nodes: list[tuple[float, float]] = []
        self.elements: list[Element] = []

        corners = [self._shared_node(*c) for c in ((0.0, 0.0), (width, 0.0), (width, height), (0.0, height))]
        self.supports = corners[:2]
        self.brace_nodes = [self._add_brace_nodes(brace) for brace in braces]
        midspan = self._shared_node(width / 2, height)  # so that the sag of an unbraced top beam is seen
        landings = {node for nodes in self.brace_nodes for node in (nodes[0], nodes[-1])} - set(corners)
        landings.add(midspan)

        for side, start, end in zip((BOTTOM, RIGHT, TOP, LEFT), corners, corners[1:] + corners[:1]):
            self._add_elements([start, end], side, landings, has_springs=side in (LEFT, RIGHT))
        for i, nodes in enumerate(self.brace_nodes):
            others = landings - {nodes[0], nodes[-1]}
            self._add_elements(nodes, N_FRAME_SIDES + i, others, has_springs=True)

        self.nodes = np.array(self._nodes)
        self.starts = np.array([element.start for element in self.elements])
        self.ends = np.array([element.end for element in self.elements])
        self.sources = np.array([element.source for element in self.elements])

    @cached_property
    def vectors(self) -> np.ndarray:
        """From the start to the end of every element."""
        return self.nodes[self.ends] - self.nodes[self.starts]

    @cached_property
    def lengths(self) -> np.ndarray:
        return np.hypot(self.vectors[:, 0], self.vectors[:, 1])

    @cached_property
    def buckling_lengths(self) -> np.ndarray:
        """For every element, the length of its member between two joints."""
        n_connected = np.bincount(np.concatenate([self.starts, self.ends]))
        stretch = [0]
        for previous, element in pairwise(self.elements):
            is_continuous = previous.source == element.source and n_connected[element.start] == 2
            stretch.append(stretch[-1] if is_continuous else stretch[-1] + 1)
        return np.bincount(stretch, weights=self.lengths)[stretch]

    def section(self, element: int) -> config.Section:
        return config.FRAME_SECTION if self.sources[element] < N_FRAME_SIDES else config.BRACE_SECTION

    def section_values(self, name: str) -> np.ndarray:
        """A property of the cross-section, for every element."""
        frame, brace = getattr(config.FRAME_SECTION, name), getattr(config.BRACE_SECTION, name)
        return np.where(self.sources < N_FRAME_SIDES, frame, brace)

    # ---------------------------------------------------------------------------------------------------

    def _shared_node(self, x: float, y: float) -> int:
        """The node at this position, or a new one."""
        for i, node in enumerate(self._nodes):
            if math.dist((x, y), node) <= config.NODE_TOLERANCE:
                return i
        return self._new_node(x, y)

    def _new_node(self, x: float, y: float) -> int:
        self._nodes.append((x, y))
        return len(self._nodes) - 1

    def _add_brace_nodes(self, brace: LineString) -> list[int]:
        first, *inner, last = brace.coords
        kept = [first]
        for point in inner:  # skip vertices that would leave an element of (almost) zero length
            if min(math.dist(point, kept[-1]), math.dist(point, last)) > config.NODE_TOLERANCE:
                kept.append(point)
        start = self._shared_node(*first)
        return [start, *(self._new_node(*point) for point in kept[1:]), self._shared_node(*last)]

    def _add_elements(self, nodes: list[int], source: int, landings: set[int], has_springs: bool) -> None:
        """Add a polyline as elements, split wherever another brace lands on it."""
        chain = [nodes[0]]
        for start, end in pairwise(nodes):
            chain += [*self._landings_between(start, end, landings), end]
        for i, (start, end) in enumerate(pairwise(chain)):
            self.elements.append(
                Element(
                    start,
                    end,
                    source,
                    spring_at_start=has_springs and i == 0,
                    spring_at_end=has_springs and i == len(chain) - 2,
                )
            )

    def _landings_between(self, start: int, end: int, landings: set[int]) -> list[int]:
        """Landings on the segment between two nodes, in order."""
        (x0, y0), (x1, y1) = self._nodes[start], self._nodes[end]
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        found = []
        for node in landings:
            x, y = self._nodes[node]
            along = ((x - x0) * dx + (y - y0) * dy) / length
            distance = abs((x - x0) * dy - (y - y0) * dx) / length
            is_inside = config.NODE_TOLERANCE < along < length - config.NODE_TOLERANCE
            if is_inside and distance <= config.NODE_TOLERANCE:
                found.append((along, node))
        return [node for _, node in sorted(found)]


@dataclass(eq=False)
class LoadCase:
    """Results for one wind direction. Forces are in the local axes of every element."""

    model: Model
    displacements: np.ndarray  # of every node, (n, 2)
    compression: np.ndarray  # negative in tension
    shear: np.ndarray  # at the start of the element
    moments: np.ndarray  # at the start and the end, (n, 2)
    loads: np.ndarray  # distributed load across the element

    def moment_at(self, elements: np.ndarray, distance: np.ndarray) -> np.ndarray:
        """Bending moment at a distance from the start of the given elements."""
        return -self.moments[elements, 0] + self.shear[elements] * distance + 0.5 * self.loads[elements] * distance**2

    @cached_property
    def max_moments(self) -> np.ndarray:
        """Largest bending moment along every element, at an end or where the shear force is zero."""
        is_loaded = self.loads != 0.0
        peak = np.where(is_loaded, -self.shear / np.where(is_loaded, self.loads, 1.0), 0.0)
        is_inside = (peak > 0.0) & (peak < self.model.lengths)
        peak_moment = np.abs(self.moment_at(np.arange(len(peak)), peak))
        return np.maximum(np.abs(self.moments).max(axis=1), np.where(is_inside, peak_moment, 0.0))

    @cached_property
    def utilisations(self) -> np.ndarray:
        """Utilisation of every element under axial force and bending (EN 1995-1-1, 6.2 and 6.3).

        Characteristic loads and strengths are used, without partial safety factors.
        """
        axial = np.abs(self.compression) / self.model.section_values("area")
        bending = self.max_moments / self.model.section_values("section_modulus") / config.BENDING_STRENGTH
        tension = axial / config.TENSION_STRENGTH + bending
        squash = (axial / config.COMPRESSION_STRENGTH) ** 2 + bending
        factor = _buckling_factor(self.model.buckling_lengths, self.model.section_values("depth"))
        buckling = np.where(factor < 1.0, axial / (factor * config.COMPRESSION_STRENGTH) + bending, 0.0)
        return np.where(self.compression >= 0.0, np.maximum(squash, buckling), tension)

    @cached_property
    def brace_bending(self) -> np.ndarray:
        """How far every brace bends between its own ends, relative to its chord."""
        ratios = []
        for nodes in self.model.brace_nodes:
            coords, moved = self.model.nodes[nodes], self.displacements[nodes]
            arc = arc_lengths(coords)
            t = (arc / arc[-1])[:, None]
            bending = moved - ((1.0 - t) * moved[0] + t * moved[-1])
            ratios.append(np.hypot(*bending.T).max() / np.hypot(*(coords[-1] - coords[0])))
        return np.array(ratios)


@dataclass(eq=False)
class WallAnalysis:
    """Results for wind from the left and from the right, and how they compare with the limits."""

    model: Model
    cases: tuple[LoadCase, LoadCase]

    @cached_property
    def sway_ratio(self) -> float:
        """Sideways displacement, relative to its limit."""
        sway = max(np.abs(case.displacements[:, 0]).max() for case in self.cases)
        return float(sway / (self.model.height * config.SWAY_LIMIT))

    @cached_property
    def sag_ratio(self) -> float:
        """Vertical displacement, relative to its limit."""
        sag = max(np.abs(case.displacements[:, 1]).max() for case in self.cases)
        return float(sag / (self.model.width * config.SAG_LIMIT))

    @cached_property
    def brace_ratio(self) -> float:
        """Bending of the braces between their own ends, relative to its limit."""
        return float(max(case.brace_bending.max(initial=0.0) for case in self.cases) / config.BRACE_LIMIT)

    @property
    def limit_ratio(self) -> float:
        """The governing displacement, relative to its limit."""
        return max(self.sway_ratio, self.sag_ratio, self.brace_ratio)

    @cached_property
    def utilisation(self) -> float:
        return float(max(case.utilisations.max() for case in self.cases))

    @property
    def passes(self) -> bool:
        """Whether the wall meets all displacement limits and is strong enough."""
        return self.limit_ratio <= 1.0 and self.utilisation <= 1.0


def analyse_wall(width: float, height: float, braces: list[LineString]) -> WallAnalysis | None:
    """Analyse a braced frame. Returns ``None`` if it cannot be solved."""
    model = Model(width, height, braces)
    if model.lengths.min() < config.NODE_TOLERANCE:
        return None
    from_left, from_right = _solve(model, wind=+1), _solve(model, wind=-1)
    if from_left is None or from_right is None:
        return None
    return WallAnalysis(model, (from_left, from_right))


def _buckling_factor(length: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Reduction of the compression strength by in-plane buckling (EN 1995-1-1, 6.3.2)."""
    slenderness = length / (depth / math.sqrt(12.0))
    relative = slenderness / math.pi * math.sqrt(config.COMPRESSION_STRENGTH / config.E_MODULUS)
    k = 0.5 * (1.0 + BUCKLING_IMPERFECTION * (relative - 0.3) + relative**2)
    slender = relative > 0.3
    root = np.sqrt(np.where(slender, k**2 - relative**2, 0.0))
    return np.where(slender, 1.0 / (k + root), 1.0)


def _solve(model: Model, wind: int) -> LoadCase | None:
    """Solve a model for wind from the left (+1) or from the right (-1)."""
    try:
        _build_in_opensees(model)
        loads = _apply_loads(model, wind)
        ops.system("BandGeneral")
        ops.numberer("RCM")
        ops.constraints("Plain")
        ops.integrator("LoadControl", 1.0)
        ops.algorithm("Linear")
        ops.analysis("Static")
        if ops.analyze(1) != 0:
            return None
        displacements = np.array([ops.nodeDisp(node + 1)[:2] for node in range(len(model.nodes))])
        forces = np.array([ops.eleForce(element + 1) for element in range(len(model.elements))])
    except ops.OpenSeesError:
        return None
    finally:
        ops.wipe()
    cos, sin = (model.vectors / model.lengths[:, None]).T
    return LoadCase(
        model,
        displacements,
        compression=cos * forces[:, 0] + sin * forces[:, 1],
        shear=-sin * forces[:, 0] + cos * forces[:, 1],
        moments=forces[:, [2, 5]],
        loads=loads,
    )


def _build_in_opensees(model: Model) -> None:
    """Define nodes, supports, elements and joint springs. OpenSees tags start at 1."""
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    ops.geomTransf("Linear", 1)
    for i, (x, y) in enumerate(model.nodes):
        ops.node(i + 1, float(x), float(y))
    for node in model.supports:
        ops.fix(node + 1, 1, 1, 0)

    # A spring joins the node of the joint to a second node at the same place, where the element ends.
    ops.uniaxialMaterial("Elastic", 1, config.JOINT_STIFFNESS)
    next_node, next_element = len(model.nodes) + 1, len(model.elements) + 1

    def attach(node: int, has_spring: bool) -> int:
        nonlocal next_node, next_element
        if not has_spring:
            return node + 1
        tag = next_node
        ops.node(tag, *map(float, model.nodes[node]))
        ops.element("zeroLength", next_element, node + 1, tag, "-mat", 1, "-dir", 3)
        ops.equalDOF(node + 1, tag, 1, 2)
        next_node, next_element = next_node + 1, next_element + 1
        return tag

    for i, element in enumerate(model.elements):
        start = attach(element.start, element.spring_at_start)
        end = attach(element.end, element.spring_at_end)
        section = model.section(i)
        ops.element(
            *("elasticBeamColumn", i + 1, start, end),
            *(section.area, config.E_MODULUS, section.second_moment, 1),
        )


def _apply_loads(model: Model, wind: int) -> np.ndarray:
    """Apply gravity and wind, and return the load across every element."""
    windward, leeward = (LEFT, RIGHT) if wind > 0 else (RIGHT, LEFT)
    force = {  # per mm, along x and y
        TOP: (0.0, -config.GRAVITY_LOAD),
        windward: (wind * config.WIND_PRESSURE, 0.0),
        leeward: (wind * config.WIND_SUCTION, 0.0),
    }
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    loads = np.zeros(len(model.elements))
    for i, (element, (dx, dy)) in enumerate(zip(model.elements, model.vectors)):
        if element.source in force:
            fx, fy = force[element.source]
            loads[i] = (fy * dx - fx * dy) / model.lengths[i]
            ops.eleLoad("-ele", i + 1, "-type", "-beamUniform", float(loads[i]))
    return loads
