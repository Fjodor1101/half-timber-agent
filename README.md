# Designing half-timber frames from irregular timber

A reinforcement learning agent that braces half-timber frames with naturally curved branches. Given a frame, its windows and a stock of branches, it decides where to place each branch, until the wall is stiff and strong enough. Designing a wall typically takes less than a second.

This repository accompanies the paper *A Reinforcement Learning Agent for Designing Half-Timber Frames from Irregular Timber Components* by Fjodor Serov and Gabriele Mirra (Delft University of Technology). It contains the design environment, the trained agent, the test set and the code for all experiments.

![Walls designed by the agent for four layouts and two stocks, with references from topology optimisation](figures/walls.png)

*Walls designed by the agent for four layouts (a–d), from a stock without long branches (1) and from one with four (2), and references from topology optimisation without stock constraints (3). Braces longer than 2.5 m are grey. Dashed braces turned out to be redundant and were removed.*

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

## Extract branches from LiDAR scans

The branches of the stocks were extracted from LiDAR scans of trees. Point clouds are skeletonised with [AdTree](https://github.com/tudelft3d/AdTree) (Du et al., 2019), which has to be installed separately; the skeletons are then split into parts that lie in one plane, and the straightest parts are kept for the frame:

```bash
pip install -e ".[scan]"
python scan_to_branches.py tree.laz --adtree path/to/AdTree.exe
```

The curved pieces are written to `branches/curved.obj`, in the format of a stock. [docs/branches.md](docs/branches.md) describes the method, and which of the branches in `data/training/branches.obj` it reproduces.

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
| `├ scan/` | Extraction of branches from LiDAR scans |
| `└ stock.py`, `layout.py` | Stocks and frames, and how they are generated |
| `experiments/` | Experiments, results and figures of the paper |
| `data/` | Branches for training, and the monitoring and test sets |
| `models/agent.pt` | Weights of the trained agent |
| `scan_to_branches.py` | Extraction of branches from LiDAR scans |
| `results/` | Results of the experiments |
| `tests/` | Automated tests |

[docs/implementation.md](docs/implementation.md) documents the observation, the network, the reward and the training settings, and [docs/branches.md](docs/branches.md) the extraction of branches.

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

## References

The code builds on the following methods and software:

- Andreassen, E., Clausen, A., Schevenels, M., Lazarov, B. S., & Sigmund, O. (2011). Efficient topology optimization in MATLAB using 88 lines of code. *Structural and Multidisciplinary Optimization*, 43(1), 1–16. https://doi.org/10.1007/s00158-010-0594-7
- Bendsøe, M. P., & Sigmund, O. (2003). *Topology optimization: Theory, methods, and applications*. Springer. https://doi.org/10.1007/978-3-662-05086-6
- Brody, S., Alon, U., & Yahav, E. (2022). How attentive are graph attention networks? *International Conference on Learning Representations*. https://arxiv.org/abs/2105.14491
- Du, S., Lindenbergh, R., Ledoux, H., Stoter, J., & Nan, L. (2019). AdTree: Accurate, detailed, and automatic modelling of laser-scanned trees. *Remote Sensing*, 11(18), 2074. https://doi.org/10.3390/rs11182074
- Gorges, J., Huber, M., Sauter, U. H., & Dormann, C. F. (2021). Curvature of logs—Development of and comparison between different calculation approaches. *Forests*, 12(7), 857. https://doi.org/10.3390/f12070857
- Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., & Dormann, N. (2021). Stable-Baselines3: Reliable reinforcement learning implementations. *Journal of Machine Learning Research*, 22(268), 1–8. https://jmlr.org/papers/v22/20-1364.html
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. https://arxiv.org/abs/1707.06347
- Zhang, T. Y., & Suen, C. Y. (1984). A fast parallel algorithm for thinning digital patterns. *Communications of the ACM*, 27(3), 236–239. https://doi.org/10.1145/357994.358023
- Zhu, M., McKenna, F., & Scott, M. H. (2018). OpenSeesPy: Python library for the OpenSees finite element framework. *SoftwareX*, 7, 6–11. https://doi.org/10.1016/j.softx.2017.10.009
