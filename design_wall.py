"""Design a wall from a stock of branches.

The stock is an OBJ file with one polyline per branch, in metres. For example:

    python design_wall.py data/test/stocks/stock_k2_00.obj --width 4 --height 3 --window 1.4 0.9 2.6 2.1
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from halftimber.agent import Agent
from halftimber.design import best_design, design_wall, remove_redundant_braces
from halftimber.drawing import draw_wall
from halftimber.layout import MAX_WINDOWS, Layout
from halftimber.stock import load_stock, save_polylines

MODEL = Path(__file__).parent / "models" / "agent.pt"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stock", type=Path, help="OBJ file with the branches")
    parser.add_argument("--width", type=float, default=4.0, help="width of the frame in m (trained: 2 to 6)")
    parser.add_argument("--height", type=float, default=3.0, help="height of the frame in m (trained: 2.4 to 3.6)")
    parser.add_argument(
        *("--window", "-w"),
        type=float,
        nargs=4,
        action="append",
        default=[],
        metavar=("LEFT", "BOTTOM", "RIGHT", "TOP"),
        help="a window in m, measured from the lower left corner of the frame (at most two)",
    )
    parser.add_argument("--designs", type=int, default=1, help="number of designs from which the best is chosen")
    parser.add_argument("--output", type=Path, default=Path("wall"), help="name of the files to write")
    args = parser.parse_args()
    if len(args.window) > MAX_WINDOWS:
        parser.error(f"at most {MAX_WINDOWS} windows are possible")
    return args


def main() -> None:
    args = parse_arguments()
    windows = tuple(sorted(tuple(round(1000 * side) for side in window) for window in args.window))
    layout = Layout(1000 * args.width, 1000 * args.height, windows)
    agent, stock = Agent.load(MODEL), load_stock(args.stock)
    is_single = args.designs == 1
    design = design_wall(agent, layout, stock) if is_single else best_design(agent, layout, stock, args.designs)
    design = remove_redundant_braces(design)

    verdict = "meets" if design.passes else "does not meet"
    print(f"{len(design.braces)} braces, {design.timber / 1000:.1f} m of timber")
    if design.analysis:
        print(f"The wall {verdict} the requirements (limit ratio {design.analysis.limit_ratio:.2f})")

    figure, axis = plt.subplots(layout="constrained")
    draw_wall(axis, layout, design.braces)
    figure.savefig(args.output.with_suffix(".svg"))
    save_polylines(args.output.with_suffix(".obj"), [np.array(brace.coords) for brace in design.braces])


if __name__ == "__main__":
    main()
