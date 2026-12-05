"""Let the agent generate 128 designs for the same wall and keep the passing one with the least timber.

Runs on 630 test walls: every layout with two stocks for each number of long branches. Writes results/best_of_n.jsonl.
"""

import argparse

import numpy as np

from common import all_layouts, load_agent, n_long_branches, read_stock, run, stock_names
from halftimber.design import best_design

N_DESIGNS = 128


def comparison_walls() -> list[tuple[str, str]]:
    """The test walls on which the agent is compared with more expensive methods."""
    rng = np.random.default_rng(0)
    groups = [[stock for stock in stock_names() if n_long_branches(stock) == n] for n in range(5)]
    return [
        (str(stock), layout)
        for layout in all_layouts()
        for group in groups
        for stock in rng.choice(group, 2, replace=False)
    ]


def design_best(job: tuple[str, str]) -> dict:
    stock, layout = job
    design = best_design(load_agent(), all_layouts()[layout], read_stock(stock), N_DESIGNS)
    return {"stock": stock, "layout": layout, "timber": round(design.timber) if design.passes else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    run(design_best, comparison_walls(), "best_of_n", args.processes)
