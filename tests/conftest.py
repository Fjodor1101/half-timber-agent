"""Walls under construction, shared by the tests."""

import numpy as np
import pytest

from common import all_layouts, read_stock
from halftimber.environment import WallEnv
from random_baseline import random_action


def build_randomly(layout: str, stock: str, n_braces: int, seed: int = 0) -> WallEnv:
    """Place braces at random and return the environment."""
    rng = np.random.default_rng(seed)
    env = WallEnv()
    obs, _ = env.reset(options={"layout": all_layouts()[layout], "stock": read_stock(stock)})
    while len(env.braces) < n_braces:
        obs, _, is_finished, _, _ = env.step(random_action(obs, rng))
        assert not is_finished
    env.last_observation = obs
    return env


@pytest.fixture(scope="session", params=["3x3_w0", "4.5x3_w1_00", "6x3_w2_00"])
def wall(request) -> WallEnv:
    """A wall with six randomly placed braces."""
    return build_randomly(request.param, "stock_k2_00", n_braces=6)
