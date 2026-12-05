"""Connects the network to Stable-Baselines3 for training."""

from __future__ import annotations

import math

import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import CombinedExtractor

from halftimber.agent.network import WallNetwork
from halftimber.agent.placement import TensorObs


class WallPolicy(ActorCriticPolicy):
    """Policy for PPO.

    Stopping is one of few options in the first choice, and it is punished early in training, while the agent still
    builds failing walls. To keep it from being ruled out for good, the loss has a barrier that pushes the probability
    of stopping back up once it drops below ``min_stop_probability``. Stable-Baselines3 only offers the entropy bonus to
    add a term to the loss, so the barrier is subtracted from the entropy.
    """

    def __init__(self, *args, min_stop_probability: float = 0.02, stop_barrier_scale: float = 0.0, **kwargs):
        """``stop_barrier_scale`` is the weight of the barrier, divided by the entropy coefficient of PPO."""
        self.min_stop_probability = min_stop_probability
        self.stop_barrier_scale = stop_barrier_scale
        self.value_gradient_scale = 1.0
        super().__init__(*args, features_extractor_class=CombinedExtractor, ortho_init=False, **kwargs)

    def _build(self, lr_schedule) -> None:
        self.network = WallNetwork()
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def forward(self, obs: TensorObs, deterministic: bool = False):
        state = self.network.encode(obs)
        decision = self.network.decide(state, obs, deterministic=deterministic)
        return decision.actions, self.network.value(state), decision.log_prob

    def evaluate_actions(self, obs: TensorObs, actions: torch.Tensor):
        state = self.network.encode(obs)
        decision = self.network.decide(state, obs, actions=actions)
        barrier = torch.relu(math.log(self.min_stop_probability) - decision.log_prob_stop)
        entropy = decision.entropy - self.stop_barrier_scale * barrier
        return self.network.value(state, self.value_gradient_scale), decision.log_prob, entropy

    def predict_values(self, obs: TensorObs) -> torch.Tensor:
        return self.network.value(self.network.encode(obs))

    def _predict(self, observation: TensorObs, deterministic: bool = False) -> torch.Tensor:
        state = self.network.encode(observation)
        return self.network.decide(state, observation, deterministic=deterministic).actions

    def _get_constructor_parameters(self) -> dict:
        return super()._get_constructor_parameters() | {
            "min_stop_probability": self.min_stop_probability,
            "stop_barrier_scale": self.stop_barrier_scale,
        }
