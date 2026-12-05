"""Topology optimisation of the infill of a frame with the SIMP method (Bendsøe and Sigmund, 2003).

The infill is a continuum of rectangular plane-stress elements; the frame around it consists of beams. Section, joints,
supports and loads are those of :mod:`halftimber.structure`. For a given amount of material, the method maximises the
stiffness under wind from the left and from the right. The update scheme follows Andreassen et al. (2011), "Efficient
topology optimization in MATLAB using 88 lines of code".
"""

from __future__ import annotations

import math

import numpy as np
from scipy import sparse
from scipy.linalg import solveh_banded

from halftimber import config
from halftimber.layout import Layout

ELEMENT_SIZE = 30.0
FILTER_RADIUS = 60.0
POISSON_RATIO = 0.3
PENALISATION = 3.0
MIN_STIFFNESS = 1e-9  # relative to timber
MAX_DENSITY_CHANGE = 0.2  # per iteration

# The axis of a brace has to keep this distance from a window.
WINDOW_OFFSET = config.WINDOW_CLEARANCE + config.BRACE_SECTION.depth / 2


class TopologyOptimiser:
    """Optimises the infill of one layout.

    Every grid node has two displacements. The nodes on the frame also have a rotation, and so have both ends of the
    posts, which are connected to the sill and the top beam by springs.
    """

    def __init__(self, layout: Layout):
        self.n_x, self.n_y = round(layout.width / ELEMENT_SIZE), round(layout.height / ELEMENT_SIZE)
        self.size_x, self.size_y = layout.width / self.n_x, layout.height / self.n_y
        self.column, self.row = (index.ravel() for index in np.meshgrid(range(self.n_x), range(self.n_y)))
        self.element_stiffness = _plate_stiffness(self.size_x, self.size_y)
        self.element_dofs = self._number_elements()
        self._number_rotations()
        self.frame_stiffness = self._assemble_frame()
        self.loads = np.column_stack([self._assemble_loads(wind) for wind in (+1, -1)])
        self.filter = self._density_filter()
        self.filter_weights = self.filter.sum(axis=1)
        self.is_window = np.zeros(len(self.column), dtype=bool)
        x, y = (self.column + 0.5) * self.size_x, (self.row + 0.5) * self.size_y
        for left, bottom, right, top in layout.windows:
            inside_x = (x > left - WINDOW_OFFSET) & (x < right + WINDOW_OFFSET)
            self.is_window |= inside_x & (y > bottom - WINDOW_OFFSET) & (y < top + WINDOW_OFFSET)

        supports = [self._node(0, 0), self._node(self.n_x, 0)]
        fixed = [dof for node in supports for dof in (2 * node, 2 * node + 1)]
        self.free = self._order_by_position(np.setdiff1d(np.arange(self.n_dofs), fixed))

    def optimise(self, brace_length: float, max_iterations: int = 150) -> np.ndarray:
        """Distribute as much material as braces of the given total length contain.

        Returns the density of every element, by row (from the bottom) and column.
        """
        n_full = brace_length * config.BRACE_SECTION.depth / (self.size_x * self.size_y)
        density = np.where(self.is_window, 0.0, min(1.0, n_full / (~self.is_window).sum()))
        physical, history = density, []
        for iteration in range(1, max_iterations + 1):
            compliance, gradient = self._compliance(physical)
            updated, physical = self._update(density, gradient, n_full)
            change = np.abs(updated - density).max()
            density = updated
            history.append(compliance)
            # The two load cases can keep swapping material between equivalent designs without any improvement.
            if iteration >= 30 and (change < 0.01 or abs(history[-1] - history[-11]) < 2e-3 * history[-1]):
                break
        return physical.reshape(self.n_y, self.n_x)

    def displacements(self, density: np.ndarray) -> np.ndarray:
        """Displacements for both wind directions, given the density of every element."""
        stiffness = np.outer(self._modulus(density), self.element_stiffness.ravel()).ravel()
        rows = np.repeat(self.element_dofs, 8, axis=1).ravel()
        columns = np.tile(self.element_dofs, 8).ravel()
        infill = sparse.coo_array((stiffness, (rows, columns)), shape=(self.n_dofs, self.n_dofs)).tocsc()
        total = (infill + self.frame_stiffness)[self.free][:, self.free].tocoo()

        is_upper = total.col >= total.row
        row, column = total.row[is_upper], total.col[is_upper]
        band = int((column - row).max())
        banded = np.zeros((band + 1, len(self.free)))
        banded[band + row - column, column] = total.data[is_upper]
        displacements = np.zeros((self.n_dofs, 2))
        displacements[self.free] = solveh_banded(banded, self.loads[self.free], check_finite=False)
        return displacements

    # ------------------------------------------------------------------------------------------------------
    # Optimisation
    # ------------------------------------------------------------------------------------------------------

    def _modulus(self, density: np.ndarray) -> np.ndarray:
        """Stiffness of the elements. Intermediate densities are penalised."""
        minimum = MIN_STIFFNESS * config.E_MODULUS
        return minimum + density**PENALISATION * (config.E_MODULUS - minimum)

    def _compliance(self, density: np.ndarray) -> tuple[float, np.ndarray]:
        """Compliance of both load cases together, and its gradient with respect to the densities."""
        energy = np.zeros(len(density))
        for displacements in self.displacements(density).T:
            element = displacements[self.element_dofs]
            energy += np.einsum("ij,jk,ik->i", element, self.element_stiffness, element)
        slope = (1.0 - MIN_STIFFNESS) * config.E_MODULUS * PENALISATION * density ** (PENALISATION - 1.0)
        return float(self._modulus(density) @ energy), -slope * energy

    def _update(self, density: np.ndarray, gradient: np.ndarray, n_full: float) -> tuple[np.ndarray, np.ndarray]:
        """Optimality-criteria update. Returns the densities before and after filtering."""
        gradient = np.where(self.is_window, 0.0, self.filter @ (gradient / self.filter_weights))
        volume = self.filter @ (1.0 / self.filter_weights)
        low, high = 0.0, 1e12 * max(1.0, -gradient.min())
        while (high - low) / (low + high + 1e-30) > 1e-4:
            multiplier = 0.5 * (low + high)
            scaled = density * np.sqrt(np.maximum(-gradient, 0.0) / (volume * multiplier))
            lower = np.maximum(0.0, density - MAX_DENSITY_CHANGE)
            upper = np.minimum(1.0, density + MAX_DENSITY_CHANGE)
            updated = np.where(self.is_window, 0.0, np.clip(scaled, lower, upper))
            physical = np.where(self.is_window, 0.0, (self.filter @ updated) / self.filter_weights)
            if physical.sum() > n_full:
                low = multiplier
            else:
                high = multiplier
        return updated, physical

    def _density_filter(self) -> sparse.csr_array:
        """Weights that decrease linearly with the distance between elements."""
        reach_x, reach_y = math.ceil(FILTER_RADIUS / self.size_x), math.ceil(FILTER_RADIUS / self.size_y)
        rows, columns, weights = [], [], []
        for dx in range(-reach_x, reach_x + 1):
            for dy in range(-reach_y, reach_y + 1):
                weight = FILTER_RADIUS - math.hypot(dx * self.size_x, dy * self.size_y)
                if weight <= 0:
                    continue
                column, row = self.column + dx, self.row + dy
                exists = (column >= 0) & (column < self.n_x) & (row >= 0) & (row < self.n_y)
                rows.append(np.flatnonzero(exists))
                columns.append((row * self.n_x + column)[exists])
                weights.append(np.full(exists.sum(), weight))
        indices = np.concatenate(rows), np.concatenate(columns)
        return sparse.coo_array((np.concatenate(weights), indices)).tocsr()

    # ------------------------------------------------------------------------------------------------------
    # Finite element model
    # ------------------------------------------------------------------------------------------------------

    def _node(self, column, row):
        return row * (self.n_x + 1) + column

    def _number_elements(self) -> np.ndarray:
        """Degrees of freedom of every infill element, counter-clockwise from its lower left corner."""
        corner = self._node(self.column, self.row)
        nodes = np.stack([corner, corner + 1, corner + self.n_x + 2, corner + self.n_x + 1], axis=1)
        return np.stack([2 * nodes, 2 * nodes + 1], axis=-1).reshape(-1, 8)

    def _number_rotations(self) -> None:
        """Number the rotations, after the two displacements of every grid node."""
        n_x, n_y = self.n_x, self.n_y
        self.n_grid = (n_x + 1) * (n_y + 1)
        frame = {self._node(x, y) for x in range(n_x + 1) for y in (0, n_y)}
        frame |= {self._node(x, y) for x in (0, n_x) for y in range(n_y + 1)}
        self.rotation = {node: 2 * self.n_grid + i for i, node in enumerate(sorted(frame))}
        corners = [self._node(x, y) for x in (0, n_x) for y in (0, n_y)]
        self.post_rotation = {node: 2 * self.n_grid + len(frame) + i for i, node in enumerate(corners)}
        self.n_dofs = 2 * self.n_grid + len(frame) + len(corners)

    def _frame_elements(self):
        """Nodes, rotations and direction of all beam elements."""
        for y in (0, self.n_y):
            for x in range(self.n_x):
                start, end = self._node(x, y), self._node(x + 1, y)
                yield start, end, self.rotation[start], self.rotation[end], (1.0, 0.0)
        post_rotation = self.rotation | self.post_rotation
        for x in (0, self.n_x):
            for y in range(self.n_y):
                start, end = self._node(x, y), self._node(x, y + 1)
                yield start, end, post_rotation[start], post_rotation[end], (0.0, 1.0)

    def _assemble_frame(self) -> sparse.csc_array:
        rows, columns, values = [], [], []

        def add(dofs: list[int], stiffness: np.ndarray) -> None:
            rows.extend(np.repeat(dofs, len(dofs)))
            columns.extend(np.tile(dofs, len(dofs)))
            values.extend(stiffness.ravel())

        for start, end, start_rotation, end_rotation, direction in self._frame_elements():
            length = self.size_x if direction[0] else self.size_y
            dofs = [2 * start, 2 * start + 1, start_rotation, 2 * end, 2 * end + 1, end_rotation]
            add(dofs, _beam_stiffness(length, direction))
        spring = config.JOINT_STIFFNESS * np.array([[1.0, -1.0], [-1.0, 1.0]])
        for node, rotation in self.post_rotation.items():
            add([rotation, self.rotation[node]], spring)
        return sparse.coo_array((values, (rows, columns)), shape=(self.n_dofs, self.n_dofs)).tocsc()

    def _assemble_loads(self, wind: int) -> np.ndarray:
        """Nodal forces for wind from the left (+1) or from the right (-1)."""
        loads = np.zeros(self.n_dofs)
        for x in range(self.n_x):
            start, end = self._node(x, self.n_y), self._node(x + 1, self.n_y)
            loads[[2 * start + 1, 2 * end + 1]] -= config.GRAVITY_LOAD * self.size_x / 2
            loads[self.rotation[start]] -= config.GRAVITY_LOAD * self.size_x**2 / 12
            loads[self.rotation[end]] += config.GRAVITY_LOAD * self.size_x**2 / 12
        windward, leeward = (0, self.n_x) if wind > 0 else (self.n_x, 0)
        for x, pressure in ((windward, config.WIND_PRESSURE), (leeward, config.WIND_SUCTION)):
            for y in range(self.n_y):
                loads[[2 * self._node(x, y), 2 * self._node(x, y + 1)]] += wind * pressure * self.size_y / 2
        return loads

    def _order_by_position(self, dofs: np.ndarray) -> np.ndarray:
        """Order degrees of freedom across the short side of the frame, which keeps the stiffness matrix narrow."""
        node = np.arange(self.n_dofs) // 2
        for nodes in (self.rotation, self.post_rotation):
            node[list(nodes.values())] = list(nodes)
        x, y = node % (self.n_x + 1), node // (self.n_x + 1)
        along, across = (x, y) if self.n_x >= self.n_y else (y, x)
        return dofs[np.lexsort((dofs, across[dofs], along[dofs]))]


def _plate_stiffness(a: float, b: float) -> np.ndarray:
    """Stiffness of a rectangular plane-stress element with unit modulus and the thickness of a brace."""
    nu = POISSON_RATIO
    material = np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) / (1 - nu**2)
    corner_x, corner_y = np.array([-1, 1, 1, -1]), np.array([-1, -1, 1, 1])
    stiffness = np.zeros((8, 8))
    gauss_points = (-1 / math.sqrt(3), 1 / math.sqrt(3))
    for x in gauss_points:
        for y in gauss_points:
            slope_x = corner_x * (1 + corner_y * y) / (2 * a)
            slope_y = corner_y * (1 + corner_x * x) / (2 * b)
            strain = np.zeros((3, 8))
            strain[0, 0::2] = strain[2, 1::2] = slope_x
            strain[1, 1::2] = strain[2, 0::2] = slope_y
            stiffness += strain.T @ material @ strain * (a * b / 4)
    return stiffness * config.BRACE_SECTION.width


def _beam_stiffness(length: float, direction: tuple[float, float]) -> np.ndarray:
    """Stiffness of a frame element, with two displacements and a rotation at each end."""
    axial = config.E_MODULUS * config.FRAME_SECTION.area / length
    bending = config.E_MODULUS * config.FRAME_SECTION.second_moment / length**3
    shear, coupling = 12 * bending, 6 * bending * length
    near, far = 4 * bending * length**2, 2 * bending * length**2
    local = np.array(
        [
            [axial, 0, 0, -axial, 0, 0],
            [0, shear, coupling, 0, -shear, coupling],
            [0, coupling, near, 0, -coupling, far],
            [-axial, 0, 0, axial, 0, 0],
            [0, -shear, -coupling, 0, shear, -coupling],
            [0, coupling, far, 0, -coupling, near],
        ]
    )
    cos, sin = direction
    rotation = np.kron(np.eye(2), np.array([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]]))
    return rotation.T @ local @ rotation
