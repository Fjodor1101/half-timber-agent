"""Baseline: analyse every possible placement of the next branch and take the best one.

Two rules are tested on 90 walls: the placement that leaves the stiffest wall, and the one with the largest gain in
stiffness per metre of timber. As soon as a placement makes the wall pass, the shortest such piece finishes it.
Writes results/greedy.jsonl.
"""

import argparse
import math
from itertools import product

import numpy as np

from best_of_n import comparison_walls
from common import all_layouts, read_stock, run
from halftimber.config import N_STATIONS
from halftimber.environment import Placement, WallEnv
from halftimber.structure import analyse_wall

RULES = ("stiffest", "gain per metre")


def all_placements(env: WallEnv) -> list[tuple[tuple[int, ...], Placement]]:
    """All distinct placements of the next branch, with the actions that lead to them."""
    placements = {}
    for row, cell in enumerate(env.graph.cells.values()):
        stations = list(product(range(len(cell.boundary)), range(N_STATIONS)))
        for i, start in enumerate(stations):
            for end, flip in product(stations[i + 1 :], (0, 1)):
                action = (row, *start, *end, flip)
                placement = env.find_placement(action)
                if placement:
                    shape = np.round(np.array(placement.piece.coords)).tobytes()
                    placements.setdefault(shape, (action, placement))
    return list(placements.values())


def best_placement(env: WallEnv, rule: str) -> tuple[int, ...] | None:
    """The action with the best result after one step, or ``None`` if nothing fits."""
    current = env.analysis or analyse_wall(env.layout.width, env.layout.height, [])
    best, best_score = None, (math.inf,)
    for action, placement in all_placements(env):
        piece = placement.piece
        analysis = analyse_wall(env.layout.width, env.layout.height, [*env.braces, piece])
        if analysis is None:
            continue
        if analysis.passes:
            score = (-math.inf, piece.length)
        elif rule == "stiffest":
            score = (analysis.limit_ratio, piece.length)
        else:
            score = (math.log(analysis.limit_ratio / current.limit_ratio) / piece.length, piece.length)
        if score < best_score:
            best, best_score = action, score
    return best


def brace_greedily(job: tuple[str, str, str]) -> dict:
    stock, layout, rule = job
    env = WallEnv()
    env.reset(options={"layout": all_layouts()[layout], "stock": read_stock(stock)})
    is_finished = False
    while env.stock and not (is_finished or env.passes):
        action = best_placement(env, rule)
        if action:
            _, _, is_finished, _, _ = env.step(action)
        else:
            env.discard_next_branch()
    timber = round(env.timber) if env.passes else None
    return {"stock": stock, "layout": layout, "rule": rule, "timber": timber}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    walls = [wall for wall in comparison_walls() if wall[1].endswith(("_w0", "_w1_00", "_w2_00"))]
    run(brace_greedily, [(*wall, rule) for rule in RULES for wall in walls], "greedy", args.processes)
