"""Drawing walls to scale with Matplotlib."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import shapely
from matplotlib.axes import Axes
from shapely import LineString
from shapely.plotting import plot_polygon

from halftimber.config import BRACE_SECTION, FRAME_SECTION
from halftimber.layout import Layout

LONG_PIECE = 2500.0  # between the ends of a brace


def draw_wall(axis: Axes, layout: Layout, braces: Sequence[LineString], removed: Sequence[LineString] = ()) -> None:
    """Draw a wall with its loads and supports.

    Long braces are grey, and redundant braces that have been removed are dashed. Wind is shown from the left.
    """
    width, height, half = layout.width, layout.height, FRAME_SECTION.depth / 2
    style = {"add_points": False, "facecolor": "white", "edgecolor": "black", "linewidth": 0.4}
    for window in layout.windows:
        plot_polygon(shapely.box(*window), axis, **style, hatch="/////")
    for brace in removed:
        dashed = style | {"facecolor": "none", "edgecolor": "0.5", "linestyle": "--", "zorder": 1}
        plot_polygon(_outline(brace), axis, **dashed)
    for i, brace in enumerate(braces):
        is_long = math.dist(brace.coords[0], brace.coords[-1]) > LONG_PIECE
        color = "0.75" if is_long else "white"
        plot_polygon(_outline(brace), axis, **style | {"facecolor": color}, zorder=3 - i / 100)
    frame = shapely.box(0, 0, width, height).exterior.buffer(half, join_style="mitre")
    plot_polygon(frame, axis, **style, zorder=4)

    for x in (0.0, width):
        support = [(x, -half), (x - 100, -half - 170), (x + 100, -half - 170)]
        plot_polygon(shapely.Polygon(support), axis, **style)
    for x in np.linspace(0.0, width, round(width / 500) + 1):
        _draw_load(axis, (x, height + half), (0, 350))
    for y in np.linspace(0.0, height, round(height / 500) + 1):
        _draw_load(axis, (-half, y), (-400, 0))  # pressure
        _draw_load(axis, (width + half + 200, y), (-200, 0))  # suction
    axis.set(xlim=(-600, width + 600), ylim=(-350, height + 500), aspect="equal", xticks=[], yticks=[])
    axis.spines[:].set_visible(False)


def _outline(brace: LineString) -> shapely.Polygon:
    return brace.buffer(BRACE_SECTION.depth / 2, cap_style="flat")


def _draw_load(axis: Axes, tip: tuple[float, float], offset: tuple[float, float]) -> None:
    """Draw an arrow that ends at ``tip`` and starts at an offset from it."""
    start = tip[0] + offset[0], tip[1] + offset[1]
    style = {"arrowstyle": "-|>", "mutation_scale": 3, "linewidth": 0.35, "color": "black", "shrinkA": 0, "shrinkB": 0}
    axis.annotate("", tip, start, arrowprops=style)
