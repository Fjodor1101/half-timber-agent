"""Timber stocks: reading and writing them, and generating new ones from branches of LiDAR scans."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from halftimber.geometry import Branch

MM_PER_M = 1000.0  # OBJ files are in metres


def load_stock(path: str | Path) -> list[Branch]:
    """Read a stock from an OBJ file with one polyline per branch."""
    vertices, branches = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        kind, *values = line.split() or [""]
        if kind == "v":
            vertices.append([float(value) * MM_PER_M for value in values[:3]])
        elif kind == "l":
            points = np.array([vertices[int(value) - 1] for value in values])
            branches.append(Branch.from_points(points, source=len(branches)))
    return branches


def save_polylines(path: str | Path, polylines: list[np.ndarray]) -> None:
    """Write planar polylines, such as the branches of a stock or the braces of a wall, to an OBJ file."""
    vertices, lines, n = [], [], 0
    for polyline in polylines:
        vertices += [f"v {x:.6f} {y:.6f} 0.000000" for x, y in polyline / MM_PER_M]
        lines.append("l " + " ".join(str(n + i + 1) for i in range(len(polyline))))
        n += len(polyline)
    Path(path).write_text("\n".join(vertices + lines) + "\n", encoding="utf-8", newline="\n")


class StockGenerator:
    """Generates stocks that resemble urban leftover wood: many short branches and a few long ones.

    Every stock draws its own number of branches, tree size, crookedness and preference for long or short
    branches. Its branches are then copied from the pool and distorted one by one.
    """

    N_BRANCHES = (20, 40)
    TREE_SIZE = (0.6, 1.2)
    TREE_CROOKEDNESS = (1.2, 4.0)
    LENGTH_PREFERENCE = (-1.0, 1.0)
    LENGTH_VARIATION = (0.85, 1.15)
    BOW_VARIATION = (0.7, 1.4)
    MAX_RELATIVE_BOW = 0.45

    SHORT_CHORD = (800.0, 2500.0)
    LONG_CHORD = (2500.0, 7000.0)
    LONG_CHORD_DECAY = 1250.0  # long branches get exponentially rarer with their length
    LONG_BRANCH_ODDS = (0.35, 0.30, 0.20, 0.10, 0.05)  # of 0, 1, 2, 3 and 4 long branches in a stock

    def __init__(self, pool: list[Branch], long_branch_odds: tuple[float, ...] = LONG_BRANCH_ODDS):
        self.pool = [branch.coords for branch in pool]
        self.pool_chords = np.array([branch.chord for branch in pool])
        self.long_branch_odds = np.array(long_branch_odds)

    def sample(self, rng: np.random.Generator) -> list[Branch]:
        """Generate a stock."""
        n_branches = int(rng.integers(self.N_BRANCHES[0], self.N_BRANCHES[1] + 1))
        size = rng.uniform(*self.TREE_SIZE)
        crookedness = rng.uniform(*self.TREE_CROOKEDNESS)
        weights = (self.pool_chords / self.pool_chords.mean()) ** rng.uniform(*self.LENGTH_PREFERENCE)
        odds = weights / weights.sum()
        n_long = rng.choice(len(self.long_branch_odds), p=self.long_branch_odds)

        def distorted_branch() -> np.ndarray:
            coords = self.pool[rng.choice(len(self.pool), p=odds)]
            return self._distort(coords, size, crookedness, rng)

        coords = [self._short_branch(distorted_branch) for _ in range(n_branches - n_long)]
        coords += [self._long_branch(distorted_branch, rng) for _ in range(n_long)]
        return [Branch(xy, source=i) for i, xy in enumerate(coords)]

    def _short_branch(self, distorted_branch) -> np.ndarray:
        low, high = self.SHORT_CHORD
        for _ in range(200):
            coords = distorted_branch()
            if low <= coords[-1, 0] <= high:
                return coords
        # The tree is too large or too small for this range: scale the last branch into it.
        return coords * (min(max(coords[-1, 0], low), high) / coords[-1, 0])

    def _long_branch(self, distorted_branch, rng: np.random.Generator) -> np.ndarray:
        low, high = self.LONG_CHORD
        tail = 1.0 - np.exp(-(high - low) / self.LONG_CHORD_DECAY)
        chord = low - self.LONG_CHORD_DECAY * np.log(1.0 - rng.random() * tail)
        coords = distorted_branch()
        return coords * (chord / coords[-1, 0])

    def _distort(self, coords, size: float, crookedness: float, rng: np.random.Generator) -> np.ndarray:
        """Reverse, mirror, scale and bend a branch at random."""
        coords = coords.copy()
        if rng.random() < 0.5:
            coords = coords[::-1].copy()
            coords[:, 0] = coords[0, 0] - coords[:, 0]
        if rng.random() < 0.5:
            coords[:, 1] *= -1
        length_scale = size * rng.uniform(*self.LENGTH_VARIATION)
        bow_scale = crookedness * rng.uniform(*self.BOW_VARIATION)
        coords *= [length_scale, length_scale * bow_scale]
        relative_bow = np.abs(coords[:, 1]).max() / coords[-1, 0]
        if relative_bow > self.MAX_RELATIVE_BOW:
            coords[:, 1] *= self.MAX_RELATIVE_BOW / relative_bow
        return coords
