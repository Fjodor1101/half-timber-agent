"""Test the agent on all 15,750 walls of the test set (250 stocks, 63 layouts).

Writes results/agent.jsonl, with the outcome of every wall before and after removing redundant braces.
"""

import argparse
from itertools import product

from shapely import LineString

from common import all_layouts, load_agent, read_stock, run, stock_names
from halftimber.design import Design, remove_redundant_braces
from halftimber.environment import WallEnv
from halftimber.layout import Layout


def design_test_wall(job: tuple[str, str]) -> dict:
    stock, layout = job
    agent, env = load_agent(), WallEnv()
    obs, _ = env.reset(options={"layout": all_layouts()[layout], "stock": read_stock(stock)})
    is_finished, ratios = False, []
    while not is_finished:
        obs, _, is_finished, _, _ = env.step(agent.act(obs))
        if len(env.braces) > len(ratios):
            ratios.append(env.analysis and round(env.analysis.limit_ratio, 4))
    design = Design(env.layout, env.braces, env.analysis)
    lean = remove_redundant_braces(design)
    return {
        "stock": stock,
        "layout": layout,
        "passes": design.passes,
        "timber": round(design.timber),
        "limit_ratio_after_brace": ratios,
        "brace_types": [brace_type(brace, env.layout) for brace in design.braces],
        "branches": [branch.source for branch in env.sources],
        "is_offcut": [branch.is_offcut for branch in env.sources],
        "timber_without_redundant": round(lean.timber),
        "n_redundant": len(lean.removed),
    }


def brace_type(brace: LineString, layout: Layout) -> str:
    """Classify a brace by the members it connects."""
    ends = sorted(_member_at(x, y, layout) for x, y in (brace.coords[0], brace.coords[-1]))
    return {
        ("beam", "post"): "corner",  # between a post and the sill or the top beam
        ("beam", "brace"): "prop",  # from the sill or the top beam onto another brace
        ("brace", "brace"): "tie",  # between two braces
    }.get(tuple(ends), "other")


def _member_at(x: float, y: float, layout: Layout, tolerance: float = 5.0) -> str:
    if min(abs(x), abs(x - layout.width)) < tolerance:
        return "post"
    return "beam" if min(abs(y), abs(y - layout.height)) < tolerance else "brace"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    run(design_test_wall, product(stock_names(), all_layouts()), "agent", args.processes)
