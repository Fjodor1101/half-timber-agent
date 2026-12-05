import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from shapely import box

from common import ROOT
from halftimber import config, reward
from halftimber.environment import STOP_ACTION, WallEnv
from halftimber.stock import StockGenerator, load_stock


@pytest.fixture(scope="module")
def training_env() -> WallEnv:
    return WallEnv(StockGenerator(load_stock(ROOT / "data" / "training" / "branches.obj")))


def test_follows_the_gymnasium_interface(training_env):
    check_env(training_env, skip_render_check=True)


def test_braces_respect_the_placement_rules(wall):
    windows = [box(*window) for window in wall.layout.windows]
    for brace in wall.braces:
        assert brace.length >= config.MIN_PIECE_LENGTH
        assert all(brace.distance(window) >= config.WINDOW_CLEARANCE for window in windows)
    assert min(cell.polygon.area for cell in wall.graph.cells.values()) >= config.MIN_CELL_AREA


def test_stock_is_used_from_long_to_short(wall):
    chords = [branch.chord for branch in wall.stock]
    assert chords == sorted(chords, reverse=True)


def test_stopping_without_braces_is_penalised(training_env):
    training_env.reset(seed=1)
    _, step_reward, is_finished, _, _ = training_env.step(STOP_ACTION)
    assert is_finished
    assert step_reward == reward.EMPTY_WALL


def test_passing_walls_score_above_failing_walls():
    reference = reward.reference_length(4000.0, 3000.0)
    passing = [reward.final_reward(1.0, 1.0, timber, reference) for timber in np.linspace(1e3, 1e5, 50)]
    failing = [reward.final_reward(ratio, 0.5, 5e3, reference) for ratio in np.linspace(1.001, 50, 50)]
    assert min(passing) > max(failing) > min(failing) > reward.EMPTY_WALL
    assert passing == sorted(passing, reverse=True)
    assert failing == sorted(failing, reverse=True)
