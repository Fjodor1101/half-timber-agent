"""Extract planar branches from LiDAR scans of trees.

Point clouds (LAS, LAZ or XYZ, in metres) are skeletonised with AdTree, which has to be installed separately; its
skeletons (PLY) can also be given directly. For example:

    python scan_to_branches.py tree.laz --adtree path/to/AdTree.exe
    python scan_to_branches.py tree_a_skeleton.ply tree_b_skeleton.ply --output-dir branches

The trees are cut together. Three OBJ files are written, with one polyline per piece in metres: `curved.obj` (the
curved pieces, the input for stocks), `straight.obj` (straight pieces) and `members.obj` (the frame members).
"""

import argparse
from pathlib import Path

from halftimber.scan import Settings, cut_pieces, read_skeleton, save_pieces
from halftimber.scan.pointcloud import read_points, run_adtree, save_local_xyz

POINT_CLOUDS = (".las", ".laz", ".xyz")


def parse_arguments() -> argparse.Namespace:
    defaults = Settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", type=Path, nargs="+", help="point clouds or AdTree skeletons of trees")
    parser.add_argument("--adtree", type=Path, help="AdTree executable, needed for point clouds")
    parser.add_argument("--output-dir", type=Path, default=Path("branches"), help="folder for the results")
    parser.add_argument(
        "--member",
        type=str,
        nargs=3,
        action="append",
        metavar=("NAME", "LENGTH", "COUNT"),
        help="a straight frame member to cut first, with its length in m (default: two 4 m beams, two 3 m posts)",
    )
    parser.add_argument("--min-diameter", type=float, default=defaults.min_diameter, help="m, thinner is dropped")
    parser.add_argument("--planarity", type=float, default=defaults.planarity, help="m, distance from the plane")
    parser.add_argument("--straight-limit", type=float, default=defaults.straight_limit, help="bow in cm/m")
    parser.add_argument("--min-length", type=float, default=defaults.min_length, help="m, shortest piece")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    members = tuple((name, float(length), int(count)) for name, length, count in args.member or [])
    settings = Settings(
        min_diameter=args.min_diameter,
        planarity=args.planarity,
        straight_limit=args.straight_limit,
        min_length=args.min_length,
        **({"members": members} if members else {}),
    )

    skeletons = []
    for path in args.inputs:
        if path.suffix.lower() in POINT_CLOUDS:
            if args.adtree is None:
                raise SystemExit(f"{path.name} is a point cloud: give the AdTree executable with --adtree")
            xyz = args.output_dir / "skeletons" / f"{path.stem}.xyz"
            xyz.parent.mkdir(parents=True, exist_ok=True)
            origin = save_local_xyz(read_points(path), xyz)
            print(f"{path.name}: lowest corner {origin.round(3)} m moved to the origin")
            path = run_adtree(args.adtree, xyz, xyz.parent)
        skeletons.append(read_skeleton(path))

    cutting = cut_pieces(skeletons, settings)
    for name, pieces in (("curved", cutting.curved), ("straight", cutting.straight), ("members", cutting.members)):
        save_pieces(pieces, args.output_dir / f"{name}.obj")

    print(f"\n{'Tree':<40} {'Members':>8} {'Curved':>8} {'Straight':>9} {'Curved m':>9}")
    for skeleton in skeletons:
        groups = (cutting.members, cutting.curved, cutting.straight)
        members, curved, straight = (sum(piece.tree == skeleton.name for piece in group) for group in groups)
        length = sum(piece.length for piece in cutting.curved if piece.tree == skeleton.name)
        print(f"{skeleton.name:<40} {members:>8} {curved:>8} {straight:>9} {length:>9.1f}")
    for name, _, count in settings.members:
        missing = count - sum(member.role == name for member in cutting.members)
        if missing:
            print(f"Not enough straight timber for {missing} {name}(s)")
    print(f"\nWritten to {args.output_dir}")


if __name__ == "__main__":
    main()
