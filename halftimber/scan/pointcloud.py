"""Point clouds of trees, and their skeletons from AdTree.

AdTree (Du et al., 2019; https://github.com/tudelft3d/AdTree) is a separate program under the GPL-3.0 licence. It is
not part of this repository and is called as an executable.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np


def read_points(path: str | Path) -> np.ndarray:
    """Read the coordinates of a point cloud in m from a LAS, LAZ or XYZ file."""
    path = Path(path)
    if path.suffix.lower() in (".las", ".laz"):
        import laspy  # optional dependency, see pyproject.toml

        cloud = laspy.read(path)
        return np.column_stack([np.asarray(cloud.x), np.asarray(cloud.y), np.asarray(cloud.z)])
    return np.loadtxt(path, usecols=(0, 1, 2))


def save_local_xyz(points: np.ndarray, path: str | Path) -> np.ndarray:
    """Write a point cloud relative to its lowest corner and return that corner.

    AdTree computes in single precision, which rounds national coordinates of several million metres to decimetres.
    """
    origin = points.min(axis=0)
    np.savetxt(path, points - origin, fmt="%.4f")
    return origin


def run_adtree(adtree: str | Path, xyz: str | Path, output_dir: str | Path) -> Path:
    """Skeletonise one point cloud with AdTree and return the path of the skeleton.

    AdTree 1.1.2 ends with exit status 1 also when it succeeds, so success is judged by the skeleton file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    skeleton = output_dir / f"{Path(xyz).stem}_skeleton.ply"
    skeleton.unlink(missing_ok=True)
    run = subprocess.run([str(adtree), str(xyz), str(output_dir), "-s"], capture_output=True, text=True)
    if not skeleton.exists():
        raise RuntimeError(f"AdTree did not write {skeleton.name}:\n{run.stdout}{run.stderr}")
    return skeleton
