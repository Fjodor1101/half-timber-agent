"""Baseline: place braces at random, with the same geometric checks as the agent.

Five attempts on 3,150 test walls. An attempt ends as soon as the wall passes. Writes results/random.jsonl.
"""

import argparse
from itertools import product

import numpy as np
import torch

from common import all_layouts, read_stock, run, stock_names, stocks_per_group
from halftimber.agent.placement import feasible_ends, trace_cell, without_failed
from halftimber.environment import WallEnv
from halftimber.observation import Observation

N_ATTEMPTS = 5


def random_action(obs: Observation, rng: np.random.Generator) -> np.ndarray:
    """Draw a feasible placement, one choice after the other."""

    def choose(mask: np.ndarray) -> int:
        return int(rng.choice(np.flatnonzero(mask)))

    stations = obs["cell_stations_feasible"].astype(bool)
    cell = choose(stations.any(axis=(1, 2)))
    start_member = choose(stations[cell].any(axis=1))
    start_station = choose(stations[cell, start_member])
    batch = {key: torch.from_numpy(value)[None] for key, value in obs.items()}
    start = tuple(torch.tensor([index]) for index in (cell, start_member, start_station))
    ends = feasible_ends(batch, trace_cell(batch, start[0]), *start[1:])
    ends = without_failed(batch, ends, start)[0].numpy()
    end_member = choose(ends.any(axis=1))
    end_station = choose(ends[end_member])
    return np.array([cell, start_member, start_station, end_member, end_station, choose(np.ones(2))])


def brace_at_random(job: tuple[str, str]) -> dict:
    stock, layout = job
    wall = stock_names().index(stock) * len(all_layouts()) + list(all_layouts()).index(layout)
    attempts = []
    for attempt in range(N_ATTEMPTS):
        rng = np.random.default_rng([1000, wall, attempt])
        env = WallEnv()
        obs, _ = env.reset(options={"layout": all_layouts()[layout], "stock": read_stock(stock)})
        is_finished = False
        while not (is_finished or env.passes or not env.stock):
            rng.random()  # unused, but needed to reproduce the published results exactly
            obs, _, is_finished, _, _ = env.step(random_action(obs, rng))
        attempts.append(round(env.timber) if env.passes else None)
    return {"stock": stock, "layout": layout, "timber_of_attempts": attempts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    run(brace_at_random, product(stocks_per_group(10), all_layouts()), "random", args.processes)
