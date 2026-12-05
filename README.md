# Designing half-timber frames from irregular timber

A reinforcement learning agent that braces half-timber frames with naturally curved branches. Given a frame, its windows and a stock of branches, it decides where to place each branch, until the wall is stiff and strong enough. Designing a wall typically takes less than a second.

This repository accompanies the paper *A Reinforcement Learning Agent for Designing Half-Timber Frames from Irregular Timber Components* by Fjodor Serov and Gabriele Mirra (Delft University of Technology). It contains the design environment, the trained agent, the test set and the code for all experiments.

![Walls designed by the agent for four layouts and two stocks, with references from topology optimisation](figures/walls.png)

*Walls designed by the agent for four layouts (a–d), from a stock without long branches and from one with four, and the references from topology optimisation (TO) without stock constraints, with the optimised continuum in grey. For each layout and group, a stock whose wall's timber is among the closest to the median. The agent's walls are shown as designed, with the braces numbered in the order of placement, and their timber is given relative to the TO reference. All walls are drawn at one scale.*

## Installation

Python 3.11 or later is required. A graphics card is not.

```bash
pip install -e .
```

`requirements.txt` lists the exact package versions with which the published results were obtained.

## Design a wall

```bash
python design_wall.py data/test/stocks/stock_k2_00.obj --width 4 --height 3 --window 1.4 0.9 2.6 2.1
```

The stock is an OBJ file with one polyline per branch, in metres. The command writes a drawing (`wall.svg`) and the braces (`wall.obj`). With `--designs 32`, the agent generates 32 designs and keeps the one with the least timber. All options are listed by `--help`.

In Python:

```python
from halftimber.agent import Agent
from halftimber.design import design_wall
from halftimber.layout import Layout
from halftimber.stock import load_stock

agent = Agent.load("models/agent.pt")
stock = load_stock("data/test/stocks/stock_k2_00.obj")
design = design_wall(agent, Layout(width=4000, height=3000), stock)
print(design.passes, design.timber)
```

## Repository

| Path | Contents |
|---|---|
| `halftimber/` | The Python package |
| `├ environment.py` | The design task as a [Gymnasium](https://gymnasium.farama.org) environment |
| `├ structure.py` | Structural analysis and requirements |
| `├ wall_graph.py`, `geometry.py`, `feasibility.py` | Geometry of the wall and the placement rules |
| `├ observation.py`, `reward.py` | What the agent observes, and how its designs are rewarded |
| `├ agent/` | The graph neural network |
| `├ topology/` | Topology optimisation |
| `└ stock.py`, `layout.py` | Stocks and frames, and how they are generated |
| `experiments/` | Experiments, results and figures of the paper |
| `data/` | Branches for training, and the monitoring and test sets |
| `models/agent.pt` | Weights of the trained agent |
| `results/` | Results of the experiments |
| `tests/` | Automated tests |

[docs/implementation.md](docs/implementation.md) documents the observation, the network, the reward and the training settings.

## Reproduce the paper

The numbers and figures of the paper are computed from the files in `results/`:

```bash
python experiments/paper_results.py
python experiments/figures.py
```

To repeat an experiment, delete its file in `results/` and run the script. All experiments run in parallel and continue where they were interrupted. The times below are for one processor core.

| Experiment | Script | Result | Time |
|---|---|---|---|
| Agent on the test set | `evaluate_agent.py` | `agent.jsonl` | 2 h |
| Best of 128 designs | `best_of_n.py` | `best_of_n.jsonl` | 15 h |
| Random placement | `random_baseline.py` | `random.jsonl` | 7 h |
| Greedy placement | `greedy_baseline.py` | `greedy.jsonl` | 25 h |
| Topology optimisation | `topology_reference.py` | `topology.jsonl` | 4 h |
| Time per design | `measure_speed.py` | `speed.jsonl` | 5 min |

## Train the agent

```bash
python train.py runs/stage1 --steps 6000000 --no-windows
python train.py runs/stage2 --steps 3000000 --resume runs/stage1
```

Both stages together take about 40 hours on a laptop. Progress can be followed with `tensorboard --logdir runs`.

## Citation

If you use this work, please cite the paper (see [CITATION.cff](CITATION.cff)).
