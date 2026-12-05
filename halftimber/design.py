"""Designing walls with a trained agent."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from shapely import LineString, Point

from halftimber.agent import Agent
from halftimber.environment import WallEnv
from halftimber.geometry import Branch
from halftimber.layout import Layout
from halftimber.structure import WallAnalysis, analyse_wall


@dataclass(frozen=True)
class Design:
    """A finished wall."""

    layout: Layout
    braces: list[LineString]
    analysis: WallAnalysis | None
    removed: tuple[LineString, ...] = ()  # braces that turned out to be redundant

    @property
    def passes(self) -> bool:
        return self.analysis is not None and self.analysis.passes

    @property
    def timber(self) -> float:
        """Total length of the braces."""
        return sum(brace.length for brace in self.braces)

    @property
    def rank(self) -> tuple[bool, float]:
        """Sorts designs: passing walls with the least timber first, then the failing wall closest to its limits."""
        if self.passes:
            return False, self.timber
        return True, self.analysis.limit_ratio if self.analysis else float("inf")


def design_wall(agent: Agent, layout: Layout, stock: list[Branch]) -> Design:
    """Let the agent design a wall. It decides itself when the wall is finished."""
    env = WallEnv()
    obs, _ = env.reset(options={"layout": layout, "stock": stock})
    is_finished = False
    while not is_finished:
        obs, _, is_finished, _, _ = env.step(agent.act(obs))
    return Design(layout, env.braces, env.analysis)


def design_variant(agent: Agent, layout: Layout, stock: list[Branch], seed: int | None = None) -> Design:
    """Let the agent continue until the wall passes. With a seed, its choices are sampled."""
    if seed is not None:
        torch.manual_seed(seed)
    env = WallEnv()
    obs, _ = env.reset(options={"layout": layout, "stock": stock})
    is_finished = False
    while not (is_finished or env.passes):
        action = agent.act(obs, deterministic=seed is None, can_stop=False)
        obs, _, is_finished, _, _ = env.step(action)
    return Design(layout, env.braces, env.analysis)


def best_design(agent: Agent, layout: Layout, stock: list[Branch], n_designs: int) -> Design:
    """Design several variants of a wall and keep the passing one with the least timber."""
    seeds = [None, *range(1, n_designs)]
    return min((design_variant(agent, layout, stock, seed) for seed in seeds), key=lambda design: design.rank)


def remove_redundant_braces(design: Design) -> Design:
    """Remove braces from a passing wall, the longest first, as long as it still passes.

    Only braces on which no other brace ends can be removed.
    """
    if not design.passes:
        return design
    layout, braces = design.layout, design.braces
    for brace in sorted(braces, key=lambda brace: -brace.length):
        others = [other for other in braces if other is not brace]
        if not others or any(_ends_on(other, brace) for other in others):
            continue
        analysis = analyse_wall(layout.width, layout.height, others)
        if analysis and analysis.passes:
            removed = (*design.removed, brace)
            return remove_redundant_braces(replace(design, braces=others, analysis=analysis, removed=removed))
    return design


def _ends_on(brace: LineString, other: LineString) -> bool:
    return min(other.distance(Point(brace.coords[0])), other.distance(Point(brace.coords[-1]))) < 1.0
