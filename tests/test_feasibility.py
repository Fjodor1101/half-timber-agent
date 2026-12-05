import numpy as np
import torch

from halftimber.agent.placement import feasible_ends, trace_cell
from random_baseline import random_action


def test_agent_and_environment_agree(wall):
    """Stations are feasible in the observation exactly if the agent finds a feasible end for them."""
    obs = wall.last_observation
    cells, members, stations = np.nonzero(obs["cell_members"][:, :, None] * np.ones(17) >= 0)
    batch = {key: torch.from_numpy(value).expand(len(cells), *value.shape) for key, value in obs.items()}
    cells, members, stations = (torch.from_numpy(index) for index in (cells, members, stations))
    outline = trace_cell(batch, cells)
    is_open = batch["station_open"][torch.arange(len(cells)), outline.members[torch.arange(len(cells)), members]]
    is_open = is_open[torch.arange(len(cells)), stations] > 0
    has_end = feasible_ends(batch, outline, members, stations).flatten(1).any(dim=1) & is_open
    assert torch.equal(has_end, batch["cell_stations_feasible"][0][cells, members, stations] > 0)


def test_most_feasible_placements_succeed(wall):
    rng = np.random.default_rng(0)
    obs = wall.last_observation
    fits = []
    for _ in range(50):
        *chord, _ = (int(index) for index in random_action(obs, rng))
        fits.append(any(wall.find_placement((*chord, flip)) for flip in (0, 1)))
    assert np.mean(fits) > 0.5
