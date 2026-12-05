# Implementation

This document complements the paper with the details needed to understand or reproduce the agent: what it [observes](#observation), how the [network](#network) turns this into a [placement](#placement), how designs are [rewarded](#reward), and how the agent was [trained](#training).

## Placement

In every step, the agent places the next branch of the stock, from the longest to the shortest, or stops. A placement consists of six choices:

| Choice | Options | Paper |
|---|---|---|
| Cell | 26, or stop | target cell |
| Member where the piece starts | 32 | boundary member |
| Station on this member | 17 | connection point |
| Member where the piece ends | 32 | boundary member |
| Station on this member | 17 | connection point |
| Side to which the piece bows | 2 | bow side |

The piece is cut from the base of the branch, at the first point whose straight distance from the base equals the distance between the two stations. Both of its ends therefore lie exactly on a station. What remains of the branch returns to the stock if it is at least 0.5 m long.

Choices that cannot lead to a valid placement are masked, based on the straight line between the two stations (`feasibility.py`). Whether the curved piece fits is only checked afterwards. If it only fits when it bows to the other side, it is placed that way. If it does not fit at all, the attempt fails and is masked from then on. A branch is discarded after four failed attempts, or if no placement is feasible.

## Observation

The wall is observed as a graph. The arrays below have one row per node, with room for 25 braces; unused rows are zero. *Analysis* refers to the structural analysis of the current wall, whose features are zero before the first brace. All features are scaled by fixed reference values.

| Array | Size | Features |
|---|---|---|
| `joints` | 54 × 12 | Position relative to the frame (2), frame corner, support, upper corner, on the frame; analysis: largest displacement, displacement for wind from the left (2), analysed; position in m (2) |
| `members` | 79 × 27 | Length, direction (2), midpoint relative to the frame (2), offsets from the chord at 15 stations, part of the frame, midpoint in m (2); analysis: utilisation, axial force for wind from the left and from the right, analysed |
| `station_features` | 79 × 17 × 4 | Analysis, at every station of every member: displacement, bending stress, axial force for wind from the left and from the right |
| `cells` | 26 × 11 | Relative area, relative perimeter, centroid relative to the frame (2), number of members, aspect ratio, area in 10 m², centroid in m (2), number of windows, share of the area covered by windows |
| `branches` | 32 × 20 | Stock, longest first: length, offsets from the chord at 15 points, relative bow, next in line, position in the stock, offcut |
| `next_piece` | 8 × 8 | Pieces that can be cut from the next branch: chord in m and offsets at 7 points, for 8 chords |
| `windows` | 2 × 5 | Present, left, bottom, right and top in m |
| `context` | 20 | Steps, braces, displacement, utilisation, analysed, failed attempts, timber; number of branches, number of branches over 2 m, total length of the stock, stock not empty; width, height, sway limit, sag limit; ratio of sway, sag, brace bending and the governing one to their limits, wall passes |

The remaining arrays describe how the nodes are connected and which choices are feasible.

## Network

The network has 2.6 million parameters and is 128 units wide.

1. Every type of node is encoded by its own three-layer perceptron. The stock is summarised by attention pooling and added to a global node that represents the context.
2. In four layers, members exchange messages with their joints and their cells, with separate weights for every direction (GATv2 attention, 4 heads). After every layer, the global node receives the mean of all nodes of each type and passes information back to cells and members.
3. The six choices are made in turn. Each has its own perceptron, which scores all options given the previous choices, the next branch and the global node. The choice of the last station and of the bow side also takes into account how the curved piece fits into the cell along each straight line, with the free space on both sides (`agent/placement.py`).
4. The value is estimated from the attention-pooled cells, the global node and the next branch.

## Reward

| Event | Reward |
|---|---|
| Failed attempt | −0.25 |
| Wall passes, timber *L* ≤ *L*ref | 1 + 3 (1 − *L* / *L*ref) |
| Wall passes, timber *L* > *L*ref | 1 − 0.4 (1 − exp(−(*L* − *L*ref) / *L*ref)) |
| Wall fails | max(−1.5 + 2 *P* − min(max(*u* − 1, 0), 1), −1.9) |
| No braces, or wall cannot be analysed | −2 |

*L*ref is 25 m for a frame of 4 × 3 m and proportional to the perimeter, *u* is the utilisation, and *P* is the progress towards the displacement limits (Eq. 2 in the paper). In addition, every step is rewarded with γΦ′ − Φ, where Φ = 2*P* before and Φ′ after the step. This potential is zero for an empty wall and at the end of the episode, so that it does not change which designs score best.

## Training

Every episode has a new frame (2–6 m wide, 2.4–3.6 m high), new windows and a new stock.

| Setting | Value |
|---|---|
| Algorithm | PPO (Stable-Baselines3), rewards normalised by their running standard deviation |
| Parallel environments | 10 |
| Steps per environment between updates | 2048 |
| Epochs per update, batch size | 5, 256 |
| Learning rate | 10⁻⁴ |
| Discount factor γ, GAE λ | 0.99, 0.95 |
| Clip range, target KL divergence | 0.2, 0.1 |
| Entropy coefficient | 0.03 |
| Windows in stage 1 (6 M steps) | none |
| Windows in stage 2 (3 M steps) | none, one or two in 30, 40 and 30 % of the episodes |

Three measures stabilise the start of the training:

- Stopping is initially unlikely (bias −2.5), so that the agent explores longer sequences.
- A barrier in the loss, with weight 0.05, keeps the probability of stopping above 2 %. Without it, the agent stops considering this option early on.
- During the first 200,000 steps, the gradient of the value error into the shared layers is reduced to 10 %.

A new training run leads to an agent with different weights. The published agent was trained with the same method and settings, except that the limit of 25 braces also included failed attempts during the first 0.9 M steps.

### Stocks

Stocks are generated from 113 branches, which were extracted from LiDAR scans of trees (`data/training/branches.obj`). Each stock has 20 to 40 branches. Most of them have a chord of 0.8 to 2.5 m; with odds of 35, 30, 20, 10 and 5 %, a stock contains zero to four long branches of 2.5 to 7 m. Every branch is a copy from the pool that has been scaled, bent, mirrored and reversed at random. Per stock, a common factor for the size (0.6–1.2) and for the bow (1.2–4) makes some trees larger or more crooked than others.

### Data sets

| Set | Stocks | Layouts | Purpose |
|---|---|---|---|
| `data/monitoring` | 40 | 36 | Following the progress of the training |
| `data/test` | 250, with 50 for each number of long branches from 0 to 4 | 63: frames of 3 × 3, 4.5 × 3 and 6 × 3 m, each without windows and with 10 arrangements of one and of two windows | Results in the paper |

The names of the test stocks contain the number of long branches: `stock_k2_07` has two. Lengths in the layout files are in mm.
