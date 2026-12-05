"""Draw the figures of the paper. Writes them to figures/, as SVG and PNG."""

import math

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from shapely import LineString

from common import FIGURES, RESULTS, all_layouts, load_agent, read_results, read_stock
from halftimber.config import BRACE_SECTION, FRAME_SECTION
from halftimber.design import design_wall
from halftimber.drawing import draw_wall
from halftimber.layout import Layout
from halftimber.topology import TopologyOptimiser
from paper_results import limit_ratios, load_results, load_topology_reference

MUTED = "#52514e"
STYLE = {
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "axes.edgecolor": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": "#e1e0d9",
    "grid.linewidth": 0.5,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "hatch.linewidth": 0.4,
    "svg.fonttype": "none",
}

# The walls in the comparison: for four layouts, a stock with no and one with four long branches (chord > 2.5 m). Each
# wall is among those whose timber is closest to the median for its layout and number of long branches.
WALLS = {
    "3x3_w0": ("stock_k0_13", "stock_k4_00"),
    "4.5x3_w0": ("stock_k0_01", "stock_k4_00"),
    "6x3_w0": ("stock_k0_04", "stock_k4_16"),
    "6x3_w2_00": ("stock_k0_11", "stock_k4_05"),
}
ROWS = (
    "stock without long branches (policy)",
    "stock with four long branches (policy)",
    "no stock constraint (TO reference)",
)

WALL_TEXT = 7.4  # in pt: as large as in the scheme of the method, with both figures at the same width


def plot_training() -> None:
    """Pass rate and timber on the monitoring set during training."""
    training = pd.read_csv(RESULTS / "training.csv", dtype={"windows": str})
    start_of_stage_2 = 6.02
    series = {
        "0": ("No window", "#2a78d6", "o"),
        "1": ("One window", "#eb6834", "s"),
        "2": ("Two windows", "#1baf7a", "^"),
    }
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(4.2, 4.4), sharex=True, layout="constrained")
    for axis, value in ((top, "pass_rate"), (bottom, "timber")):
        for n_windows, (label, color, marker) in series.items():
            points = training[training["windows"] == n_windows]
            steps = points["steps"] / 1e6
            axis.fill_between(steps, points[f"{value}_low"], points[f"{value}_high"], color=color, alpha=0.15, lw=0)
            axis.plot(steps, points[value], color=color, marker=marker, markersize=3.5, label=label)
        axis.axvline(start_of_stage_2, color=MUTED, linewidth=0.7, linestyle="--", zorder=1)
        axis.grid(axis="y")
    top.set(ylabel="Walls passing (%)", ylim=(0, 102))
    top.text(start_of_stage_2 - 0.1, 5, "Windows introduced", color=MUTED, fontsize=7, rotation=90, ha="right")
    top.legend(loc="lower right")
    bottom.set(ylabel="Median timber of passing walls (m)", ylim=(0, 30))
    bottom.set(xlabel="Training steps (millions)", xlim=(-0.1, 9.2), xticks=range(10))
    save(figure, "training")


def plot_construction() -> None:
    """How the limit ratio falls while the agent builds a wall."""
    agent = load_results("agent")
    ratios = limit_ratios(agent).loc[:, :16]
    reductions = 100 * (1 - ratios / ratios.shift(axis=1))
    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(3.5, 4.0), sharex=True, layout="constrained", height_ratios=(2, 1)
    )
    for (width, walls), color in zip(agent.groupby("width"), ("#86b6ef", "#2a78d6", "#104281")):
        low, middle, high = ratios.loc[walls.index].ffill(axis=1).quantile([0.25, 0.5, 0.75]).to_numpy()
        top.fill_between(ratios.columns, low, high, color=color, alpha=0.18, linewidth=0)
        top.plot(ratios.columns, middle, color=color, marker="o", markersize=2.6, label=f"{width:g} × 3 m")
        reduction = reductions.loc[walls.index]
        is_common = reduction.count() >= 200  # walls that are still under construction
        bottom.plot(reduction.median()[is_common], color=color, marker="o", markersize=2.6)
    top.axhline(1, color=MUTED, linewidth=0.7, linestyle="--")
    top.set(yscale="log", ylabel="Limit ratio after brace", ylim=(0.5, 60))
    top.set_yticks([0.5, 1, 2, 5, 10, 20, 50], ["0.5", "1", "2", "5", "10", "20", "50"])
    top.legend(loc="upper right")
    bottom.axhline(0, color=MUTED, linewidth=0.6)
    bottom.set(xlabel="Brace number", ylabel="Reduction (%)", xticks=[1, *range(2, 17, 2)])
    for axis in (top, bottom):
        axis.grid(axis="y")
    save(figure, "construction")


@mpl.rc_context({"font.family": ["Arial", "DejaVu Sans"], "font.stretch": "condensed"})  # Arial Narrow
def plot_walls() -> None:
    """Walls designed by the agent, next to the reference from topology optimisation (TO), all at one scale.

    One column per layout, one row per kind of wall. The agent's walls are shown as designed, without removing redundant
    braces, and their braces are numbered in the order of placement.
    """
    topology = read_results("topology")
    reference = load_topology_reference()
    layouts = [all_layouts()[name] for name in WALLS]
    spans = [layout.width + 1200 for layout in layouts]  # every wall with its loads, as in draw_wall
    width, header, heading, caption, gap = 7.2, 0.24, 0.17, 0.25, 0.05  # in inches
    scale = width / sum(spans)  # inches per mm, the same for all walls
    wall_height = (layouts[0].height + 850) * scale
    height = header + len(ROWS) * (heading + wall_height + caption + gap)
    figure = plt.figure(figsize=(width, height))

    def text(x: float, y: float, string: str, **style) -> None:
        figure.text(x / width, 1 - y / height, string, va="top", fontsize=WALL_TEXT, **style)

    def line(y: float) -> None:
        figure.add_artist(plt.Line2D([0, 1], [1 - y / height] * 2, color="black", linewidth=0.5))

    lefts = np.cumsum([0, *spans[:-1]]) * scale
    tops = [header + row * (heading + wall_height + caption + gap) for row in range(len(ROWS))]
    for top, title in zip(tops, ROWS):
        line(top)
        text(0.02, top + 0.06, title)
    axes = []
    for letter, layout, left, span in zip("abcd", layouts, lefts, spans):
        windows = "two windows" if layout.windows else "no window"
        frame_edge = left + (600 - FRAME_SECTION.depth / 2) * scale
        text(frame_edge, 0.06, letter, fontweight="bold")
        text(frame_edge + 0.13, 0.06, f"{layout.width / 1000:g} × {layout.height / 1000:g} m, {windows}")
        bottoms = [top + heading + wall_height for top in tops]
        size = (span * scale / width, wall_height / height)
        axes.append([figure.add_axes((left / width, 1 - bottom / height, *size)) for bottom in bottoms])

    for layout, stocks, column in zip(layouts, WALLS.values(), axes):
        labels = []
        for axis, stock in zip(column, stocks):
            design = design_wall(load_agent(), layout, read_stock(stock))
            draw_wall(axis, layout, design.braces)
            number_braces(axis, design.braces)
            ratio = design.timber / reference[layout.name]
            labels.append(f"{len(design.braces)} braces, {design.timber / 1000:.1f} m, {ratio:.2f}× TO")
        references = [result for result in topology if result["layout"] == layout.name and result["passes"]]
        best = min(references, key=lambda result: result["timber"])
        members = [LineString(member) for member in best["members"]]
        brace_length = best["material"] * 2 * (layout.width + layout.height)  # as in topology_reference.py
        draw_continuum(column[2], layout, TopologyOptimiser(layout).optimise(brace_length))
        draw_wall(column[2], layout, members)
        timber = sum(member.length for member in members)
        labels.append(f"{len(members)} members, {timber / 1000:.1f} m")
        for axis, label in zip(column, labels):
            axis.set_xlabel(label, fontsize=WALL_TEXT)
    save(figure, "walls")
    # Programs that open the SVG know Arial Narrow by its own name, not as a condensed Arial
    svg = FIGURES / "walls.svg"
    svg.write_text(svg.read_text(encoding="utf-8").replace("'Arial', ", "'Arial Narrow', 'Arial', "), encoding="utf-8")


def number_braces(axis: plt.Axes, braces: list[LineString]) -> None:
    """Write the number of every brace inside it, in the order of placement and away from other braces and numbers."""
    height = 0.75 * BRACE_SECTION.depth  # of the digits, in mm
    font = FontProperties()  # that of the figure
    marks = []
    for number, brace in enumerate(braces, start=1):
        others = [other for other in braces if other is not brace]

        def room(fraction: float) -> tuple[float, float]:
            point = brace.interpolate(fraction, normalized=True)
            clearances = [point.distance(mark) / 2 for mark in marks] + [point.distance(other) for other in others]
            return min([*clearances, 1.5 * BRACE_SECTION.depth]), -abs(fraction - 0.5)  # if free, near the middle

        fraction = max(np.linspace(0.15, 0.85, 29), key=room)
        mark = brace.interpolate(fraction, normalized=True)
        marks.append(mark)

        # The digits follow the brace, and read from left to right or, on steep braces, from bottom to top
        distance = fraction * brace.length
        before, after = brace.interpolate(distance - 80), brace.interpolate(distance + 80)
        angle = math.atan2(after.y - before.y, after.x - before.x)
        angle = (angle + math.radians(75)) % math.pi - math.radians(75)  # from -75 to 105 degrees
        digits = TextPath((0, 0), str(number), size=1, prop=font)
        box = digits.get_extents()
        place = Affine2D().translate(-(box.x0 + box.x1) / 2, -(box.y0 + box.y1) / 2).scale(height / box.height)
        place.rotate(angle).translate(mark.x, mark.y)
        axis.add_patch(PathPatch(place.transform_path(digits), facecolor="black", linewidth=0, zorder=6))


def draw_continuum(axis: plt.Axes, layout: Layout, density: np.ndarray) -> None:
    """The infill optimised by TO, as a translucent grey over the members (below the frame): the darker, the denser."""
    shade = np.zeros((*density.shape, 4))
    shade[..., 3] = 0.3 * density
    extent = (0, layout.width, 0, layout.height)
    axis.imshow(shade, extent=extent, origin="lower", interpolation="none", zorder=3.5)


def save(figure: plt.Figure, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    figure.savefig(FIGURES / f"{name}.svg")
    figure.savefig(FIGURES / f"{name}.png", dpi=300)


if __name__ == "__main__":
    mpl.use("Agg")
    plt.rcParams.update(STYLE)
    plot_training()
    plot_construction()
    plot_walls()
