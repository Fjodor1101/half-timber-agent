"""Draw the figures of the paper. Writes them to figures/, as SVG and PNG."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from shapely import LineString

from common import FIGURES, RESULTS, all_layouts, load_agent, read_results, read_stock
from halftimber.design import design_wall, remove_redundant_braces
from halftimber.drawing import draw_wall
from paper_results import limit_ratios, load_results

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

# The walls in the comparison: for every layout, a stock without long branches and one with four
WALLS = {
    "3x3_w0": ("stock_k0_07", "stock_k4_00"),
    "4.5x3_w0": ("stock_k0_08", "stock_k4_00"),
    "6x3_w0": ("stock_k0_49", "stock_k4_26"),
    "6x3_w2_00": ("stock_k0_31", "stock_k4_13"),
}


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


def plot_walls() -> None:
    """Walls designed by the agent, next to the references from topology optimisation."""
    layouts = [all_layouts()[name] for name in WALLS]
    widths = [layout.width + 1200 for layout in layouts]
    figure, axes = plt.subplots(3, 4, figsize=(7.2, 4.4), width_ratios=widths, layout="constrained")
    for letter, layout, stocks, column in zip("abcd", layouts, WALLS.values(), axes.T):
        windows = "two windows" if layout.windows else "no window"
        title = f"{letter}  {layout.width / 1000:g} × {layout.height / 1000:g} m, {windows}"
        column[0].set_title(title, fontsize=7, fontweight="bold")
        for axis, stock in zip(column, stocks):
            design = remove_redundant_braces(design_wall(load_agent(), layout, read_stock(stock)))
            draw_wall(axis, layout, design.braces, design.removed)
            axis.set_xlabel(f"{len(design.braces)} braces, {design.timber / 1000:.1f} m", fontsize=6.5)
        references = [row for row in read_results("topology") if row["layout"] == layout.name and row["passes"]]
        members = min(references, key=lambda row: row["timber"])["members"]
        timber = sum(LineString(member).length for member in members)
        draw_wall(column[2], layout, [LineString(member) for member in members])
        column[2].set_xlabel(f"{len(members)} members, {timber / 1000:.1f} m", fontsize=6.5)
    for axis, label in zip(axes[:, 0], ("1  No long branch", "2  Four long branches", "3  Topology optimisation")):
        axis.set_ylabel(label, fontsize=6.5)
    save(figure, "walls")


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
