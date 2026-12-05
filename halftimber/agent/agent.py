"""A trained agent, ready to design walls."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from halftimber.agent.network import WallNetwork
from halftimber.observation import Observation


class Agent:
    """Chooses actions in :class:`halftimber.environment.WallEnv`."""

    def __init__(self, network: WallNetwork):
        self.network = network

    @classmethod
    def load(cls, path: str | Path) -> Agent:
        """Load the weights of a trained agent."""
        network = WallNetwork()
        network.load_state_dict(torch.load(path, weights_only=True))
        return cls(network)

    def save(self, path: str | Path) -> None:
        torch.save(self.network.state_dict(), path)

    @torch.no_grad()
    def act(self, observation: Observation, deterministic: bool = True, can_stop: bool = True) -> np.ndarray:
        """Choose the most likely action, or sample one. With ``can_stop=False``, the agent only stops if it has to."""
        obs = {key: torch.from_numpy(np.asarray(value))[None] for key, value in observation.items()}
        state = self.network.encode(obs)
        decision = self.network.decide(state, obs, deterministic=deterministic, can_stop=can_stop)
        return decision.actions[0].numpy()
