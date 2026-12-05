"""Shared by all experiments: the test set, the trained agent, and running many walls in parallel."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterable
from functools import cache
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # before NumPy and PyTorch start their own threads

import torch

from halftimber.agent import Agent
from halftimber.geometry import Branch
from halftimber.layout import Layout, load_layouts
from halftimber.stock import load_stock

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
TEST_SET = ROOT / "data" / "test"

LONG_BRANCH = 2500.0  # chord of a long branch


@cache
def load_agent() -> Agent:
    torch.set_num_threads(1)
    return Agent.load(ROOT / "models" / "agent.pt")


@cache
def all_layouts() -> dict[str, Layout]:
    return {layout.name: layout for layout in load_layouts(TEST_SET / "layouts.json")}


@cache
def stock_names() -> list[str]:
    return sorted(path.stem for path in (TEST_SET / "stocks").glob("*.obj"))


@cache
def read_stock(name: str) -> list[Branch]:
    return load_stock(TEST_SET / "stocks" / f"{name}.obj")


def n_long_branches(stock: str) -> int:
    return sum(branch.chord > LONG_BRANCH for branch in read_stock(stock))


def stocks_per_group(n: int) -> list[str]:
    """The first ``n`` test stocks with each number of long branches."""
    groups: dict[int, list[str]] = {}
    for stock in stock_names():
        groups.setdefault(n_long_branches(stock), []).append(stock)
    return [stock for group in sorted(groups) for stock in groups[group][:n]]


def read_results(name: str) -> list[dict]:
    path = RESULTS / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def run(experiment: Callable[[tuple], dict], jobs: Iterable[tuple], name: str, n_processes: int) -> None:
    """Run an experiment for every job and write one result per line. Interrupted runs continue where they stopped."""
    jobs = list(jobs)[len(read_results(name)) :]
    start = time.time()
    RESULTS.mkdir(exist_ok=True)
    with Pool(n_processes) as pool, (RESULTS / f"{name}.jsonl").open("a", newline="\n") as file:
        for i, result in enumerate(pool.imap(experiment, jobs), start=1):
            file.write(json.dumps(result) + "\n")
            file.flush()
            if i % 50 == 0 or i == len(jobs):
                print(f"{i} of {len(jobs)} done after {(time.time() - start) / 60:.0f} min", flush=True)
