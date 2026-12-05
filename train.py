"""Train the agent with proximal policy optimisation (PPO).

The published agent was trained in two stages, first without and then with windows:

    python train.py runs/stage1 --steps 6000000 --no-windows
    python train.py runs/stage2 --steps 3000000 --resume runs/stage1
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from halftimber.agent import Agent
from halftimber.agent.policy import WallPolicy
from halftimber.design import design_wall
from halftimber.environment import WallEnv
from halftimber.layout import load_layouts
from halftimber.reward import DISCOUNT
from halftimber.stock import StockGenerator, load_stock

DATA = Path(__file__).parent / "data"

ENTROPY_COEFFICIENT = 0.03
PPO_SETTINGS = {
    "learning_rate": 1e-4,
    "n_steps": 2048,  # per environment, between two updates
    "batch_size": 256,
    "n_epochs": 5,
    "gamma": DISCOUNT,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "target_kl": 0.1,
    "ent_coef": ENTROPY_COEFFICIENT,
}
STOP_BARRIER_WEIGHT = 0.05
N_ENVIRONMENTS = 10

# Early value estimates are far off. Until this step, they hardly change the shared encoder.
VALUE_WARMUP_STEPS = 200_000
VALUE_WARMUP_SCALE = 0.1

CHECKPOINT_INTERVAL = 100_000
MONITORING_INTERVAL = 500_000
N_MONITORING_STOCKS = 10


class ValueWarmup(BaseCallback):
    """Limits the influence of value errors at the start of training."""

    def _on_rollout_end(self) -> None:
        is_warming_up = self.num_timesteps < VALUE_WARMUP_STEPS
        self.model.policy.value_gradient_scale = VALUE_WARMUP_SCALE if is_warming_up else 1.0

    def _on_step(self) -> bool:
        return True


class TrainingLog(BaseCallback):
    """Logs the outcome of the latest training walls, and regularly tests the agent on the monitoring set."""

    def __init__(self):
        super().__init__()
        self.layouts = load_layouts(DATA / "monitoring" / "layouts.json")
        paths = sorted((DATA / "monitoring" / "stocks").glob("*.obj"))
        self.stocks = [load_stock(path) for path in paths[:N_MONITORING_STOCKS]]
        self.next_test = 0

    def _on_rollout_end(self) -> None:
        walls = self.model.ep_info_buffer
        self._log("training", [wall["passes"] for wall in walls], [wall["timber"] for wall in walls])
        if self.num_timesteps >= self.next_test:
            agent = Agent(self.model.policy.network)
            designs = [design_wall(agent, *wall) for wall in product(self.layouts, self.stocks)]
            self._log("monitoring", [d.passes for d in designs], [d.timber for d in designs])
            self.next_test = self.num_timesteps + MONITORING_INTERVAL

    def _log(self, name: str, passes: list[bool], timber: list[float]) -> None:
        self.logger.record(f"{name}/pass_rate", np.mean(passes))
        if any(passes):
            self.logger.record(f"{name}/timber_m", np.median(np.array(timber)[np.array(passes)]) / 1000)

    def _on_step(self) -> bool:
        return True


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="folder for the trained agent, checkpoints and logs")
    parser.add_argument("--steps", type=int, required=True, help="number of training steps")
    parser.add_argument("--no-windows", action="store_true", help="train on frames without windows")
    parser.add_argument("--resume", type=Path, help="folder of an earlier run to continue from")
    parser.add_argument("--environments", type=int, default=N_ENVIRONMENTS, help="number of parallel environments")
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    torch.set_num_threads(4)  # leaves the other cores to the environments
    environments = make_vec_env(
        WallEnv,
        n_envs=args.environments,
        seed=args.seed,
        env_kwargs={
            "generator": StockGenerator(load_stock(DATA / "training" / "branches.obj")),
            "window_odds": (1.0, 0.0, 0.0) if args.no_windows else (0.3, 0.4, 0.3),
        },
        monitor_kwargs={"info_keywords": ("passes", "timber")},
        vec_env_cls=SubprocVecEnv,
    )
    if args.resume:
        environments = VecNormalize.load(args.resume / "reward_scale.pkl", environments)
        model = PPO.load(args.resume / "model", environments, tensorboard_log=args.output)
        model.set_random_seed(args.seed)
    else:
        environments = VecNormalize(environments, norm_obs=False, gamma=DISCOUNT)
        policy_settings = {"stop_barrier_scale": STOP_BARRIER_WEIGHT / ENTROPY_COEFFICIENT}
        model = PPO(
            WallPolicy,
            environments,
            **PPO_SETTINGS,
            policy_kwargs=policy_settings,
            tensorboard_log=args.output,
            seed=args.seed,
            verbose=1,
        )
    checkpoints = CheckpointCallback(
        CHECKPOINT_INTERVAL // args.environments, args.output / "checkpoints", save_vecnormalize=True
    )
    callbacks = [checkpoints, ValueWarmup(), TrainingLog()]
    model.learn(args.steps, callbacks, tb_log_name="log", reset_num_timesteps=not args.resume)

    model.save(args.output / "model")
    environments.save(args.output / "reward_scale.pkl")
    Agent(model.policy.network).save(args.output / "agent.pt")


if __name__ == "__main__":
    main()
