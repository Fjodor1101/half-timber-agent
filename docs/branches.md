# Branches from LiDAR scans

This document describes how the branches in `data/training/branches.obj`, from which all stocks are generated, are obtained from LiDAR scans of trees. The code is in [`halftimber/scan/`](../halftimber/scan) and is run with [`scan_to_branches.py`](../scan_to_branches.py).

## Installation

```bash
pip install -e ".[scan]"
```

Point clouds are skeletonised with [AdTree](https://github.com/tudelft3d/AdTree) (Du et al., 2019), a separate program under the GPL-3.0 licence that is not part of this repository. Its releases include an executable for Windows; on other systems it is built from source. AdTree is not needed for skeletons that already exist.

## Usage

```bash
python scan_to_branches.py tree.laz --adtree path/to/AdTree.exe
python scan_to_branches.py tree_a_skeleton.ply tree_b_skeleton.ply --output-dir branches
```

Point clouds can be LAS, LAZ or XYZ files in metres; skeletons are AdTree's PLY files. All trees are cut together. The results are written to `branches/`, as OBJ files with one polyline of skeleton points per piece, in metres:

| File | Contents |
|---|---|
| `curved.obj` | Curved pieces: the input for stocks |
| `straight.obj` | Straight pieces |
| `members.obj` | Straight frame members |
| `skeletons/` | Point clouds moved to a local origin, and AdTree's results for them |

`--member NAME LENGTH COUNT` replaces the default frame members, and `--help` lists the other settings.

## Method

| Step | Module | Default |
|---|---|---|
| 1. Skeleton | `pointcloud.py` | |
| 2. Thick skeleton | `skeleton.py` | diameter ≥ 0.2 m; ends joined within 0.1 m |
| 3. Branches | `skeleton.py` | 2 diameters removed at forks |
| 4. Planar parts | `planar.py` | ≤ 0.05 m from the plane |
| 5. Members and pieces | `pieces.py` | two beams of 4 m, two posts of 3 m; straight if the bow is ≤ 1 cm/m; pieces ≥ 0.5 m |

1. **Skeleton.** The point cloud is moved so that its lowest corner lies at the origin, because AdTree computes in single precision, which rounds national coordinates to decimetres. AdTree reconstructs the tree as a graph of points along the centrelines of its branches, with the radius of the branch at every point.
2. **Thick skeleton.** Only edges where the branch is at least 0.2 m in diameter at both ends are kept. Each end of a remaining branch that is also an end in the whole skeleton is then joined to the nearest other point of the thick skeleton, if that lies within 0.1 m. This restores forks where a branch starts next to another one without an edge between them.
3. **Branches.** The thick skeleton is split into branches between its ends and forks. The root is its lowest point. Where a branch leaves a fork on the side of the root, the skeleton is least reliable, so twice the diameter at the fork is removed from that end.
4. **Planar parts.** A brace lies in the plane of the wall, so every branch is split into consecutive parts that each lie within 0.05 m of a plane. All planar parts from one point to another are the edges of a graph, with weights 1 / *n*², where *n* is the number of segments of the part. The shortest path from the first to the last point of the branch then prefers few and long parts.
5. **Members and pieces.** The centreline of every part of at least 0.5 m is smoothed with a moving average over 0.2 m. Its bow is the largest distance of the smoothed centreline from the straight line between its ends, in cm per m of that line: the centreline method of Gorges et al. (2021). The straightest timber is reserved for the frame: for each member, from the longest to the shortest, the window of its length with the least bow is cut out of all parts, if that bow is at most 1 cm/m. Windows start every 0.05 m along a part; towards the middle of a part their bow counts up to 10 % more, so that the remainders stay long. The remainders return to the parts. Finally, every part of at least 0.5 m becomes a piece: a curved one if its bow is above 1 cm/m, otherwise a straight one.

## The branches of the stocks

`data/training/branches.obj` contains 113 curved branches, all of them parts of AdTree skeletons:

| Branches | Origin | Reproduced by `scan_to_branches.py` |
|---|---|---|
| 49 | All curved pieces of the tree `almere-001`, with the default settings | Exactly |
| 11 | From the 20 most curved pieces of at least 1.5 m, when the default settings are applied to 17 skeletons together (4 from `QuePet_04`, 3 from `QuePet_05`, 2 from `AcePse_01`, 1 each from `ahn3_delft` and `Lille_2`) | Exactly |
| 53 | Parts of `almere-001` from an earlier run whose settings were not recorded: 51 curved pieces and 2 frame members | No |

The stock generator only uses the shape of a branch: each is laid into its own plane, with its base at the origin and its tip on the *x* axis (`Branch.from_points`).

The skeletons themselves are not part of this repository.

## References

Du, S., Lindenbergh, R., Ledoux, H., Stoter, J., & Nan, L. (2019). AdTree: Accurate, detailed, and automatic modelling of laser-scanned trees. *Remote Sensing*, 11(18), 2074. https://doi.org/10.3390/rs11182074

Gorges, J., Huber, M., Sauter, U. H., & Dormann, C. F. (2021). Curvature of logs—Development of and comparison between different calculation approaches. *Forests*, 12(7), 857. https://doi.org/10.3390/f12070857
