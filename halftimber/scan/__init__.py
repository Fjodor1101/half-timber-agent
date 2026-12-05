"""From LiDAR scans of trees to the planar branches of a stock.

1. A point cloud of a standing tree is moved to a local origin and skeletonised with AdTree (Du et al., 2019), which
   returns a graph of points with the radius of the branch at each point (`pointcloud`).
2. The skeleton is reduced to its thick parts and split into branches between forks; each branch is shortened where
   it leaves a fork (`skeleton`).
3. Each branch is split into as few parts as possible that lie in one plane (`planar`).
4. The straightest windows are cut out as frame members, and every remaining part becomes a piece of the stock: a
   curved one if its bow, measured on the smoothed centreline after Gorges et al. (2021), is above a limit, a straight
   one otherwise (`pieces`).

Lengths are in metres in this subpackage, as in the scans and in the OBJ files.
"""

from halftimber.scan.pieces import Cutting, Piece, Settings, cut_pieces, save_pieces
from halftimber.scan.skeleton import Skeleton, read_skeleton

__all__ = ["Cutting", "Piece", "Settings", "Skeleton", "cut_pieces", "read_skeleton", "save_pieces"]
