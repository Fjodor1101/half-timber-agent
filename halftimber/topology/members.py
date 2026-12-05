"""Conversion of an optimised continuum into bracing members, which can be analysed like the braces of the agent."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import combinations, groupby

import numpy as np
from shapely import LineString, Point, box
from skimage.measure import label
from skimage.morphology import skeletonize

from halftimber.layout import Layout
from halftimber.structure import WallAnalysis, analyse_wall

SOLID_DENSITY = 0.5
MIN_ISLAND = 12  # elements
SIMPLIFICATION = 60.0  # largest deviation of a simplified member from the skeleton
CONTACT_DISTANCE = 100.0  # a member that comes this close to the frame is connected to it
MERGE_DISTANCE = 150.0  # joints closer together than this become one
SNAP_DISTANCE = 200.0  # loose ends closer to the frame than this are moved onto it
EXTENSION = 400.0  # loose ends that point at the frame are extended by up to this length

Coordinates = tuple[float, float]


@dataclass(frozen=True)
class Member:
    start: int  # joints
    end: int
    coords: tuple[Coordinates, ...]

    @property
    def line(self) -> LineString:
        return LineString(self.coords)

    @property
    def joints(self) -> tuple[int, int]:
        return self.start, self.end

    def reversed(self) -> Member:
        return Member(self.end, self.start, self.coords[::-1])


class MemberNetwork:
    """Members and the joints that connect them, inside a frame."""

    def __init__(self, layout: Layout, joints: dict[int, Coordinates], members: list[Member]):
        self.layout, self.joints, self.members = layout, joints, members

    @property
    def lines(self) -> list[LineString]:
        return [member.line for member in self.members]

    @property
    def timber(self) -> float:
        """Total length of the members."""
        return sum(line.length for line in self.lines)

    def analyse(self) -> WallAnalysis | None:
        return analyse_wall(self.layout.width, self.layout.height, self.lines) if self.members else None

    def without(self, member: Member) -> MemberNetwork:
        """The network without a member, and without everything that only this member supported."""
        members = [other for other in self.members if other is not member]
        network = MemberNetwork(self.layout, dict(self.joints), members)
        network.clean_up()
        return network

    def clean_up(self) -> None:
        """Remove members that carry no load, and join members that continue through a joint."""
        self._remove_loose_members()
        self._join_continuous_members()

    def is_on_frame(self, joint: int) -> bool:
        return self.distance_to_frame(self.joints[joint]) <= 1.0

    def distance_to_frame(self, point: Coordinates) -> float:
        (x, y), width, height = point, self.layout.width, self.layout.height
        return min(abs(x), abs(width - x), abs(y), abs(height - y))

    def closest_on_frame(self, point: Coordinates) -> Coordinates:
        width, height = self.layout.width, self.layout.height
        x, y = min(max(point[0], 0.0), width), min(max(point[1], 0.0), height)
        return min([(0.0, y), (width, y), (x, 0.0), (x, height)], key=lambda other: math.dist(point, other))

    def n_members_at(self, joint: int) -> int:
        return sum(member.joints.count(joint) for member in self.members)

    def add_joint(self, position: Coordinates) -> int:
        joint = max(self.joints) + 1
        self.joints[joint] = position
        return joint

    def move_members_to_joints(self) -> None:
        """Let all members end exactly at their joints."""
        self.members = [
            replace(member, coords=(self.joints[member.start], *member.coords[1:-1], self.joints[member.end]))
            for member in self.members
        ]

    def _remove_loose_members(self) -> None:
        def is_loose(member: Member) -> bool:
            return member.start == member.end or any(
                self.n_members_at(joint) == 1 and not self.is_on_frame(joint) for joint in member.joints
            )

        while any(loose := [is_loose(member) for member in self.members]):
            self.members = [member for member, remove in zip(self.members, loose) if not remove]

        # Closed shapes that nothing connects to the frame
        connected = {joint for joint in self.joints if self.is_on_frame(joint)}
        while (
            new := {joint for member in self.members if connected & set(member.joints) for joint in member.joints}
            - connected
        ):
            connected |= new
        self.members = [member for member in self.members if member.start in connected]
        used = {joint for member in self.members for joint in member.joints}
        self.joints = {joint: position for joint, position in self.joints.items() if joint in used}

    def _join_continuous_members(self) -> None:
        def joined_at(joint: int) -> tuple[list[Member], Member] | None:
            parts = [member for member in self.members if joint in member.joints]
            if len(parts) != 2 or self.is_on_frame(joint):
                return None
            first = parts[0] if parts[0].end == joint else parts[0].reversed()
            second = parts[1] if parts[1].start == joint else parts[1].reversed()
            if first.start in (joint, second.end):
                return None
            return parts, Member(first.start, second.end, first.coords + second.coords[1:])

        while found := next(((joint, j) for joint in self.joints if (j := joined_at(joint))), None):
            joint, (parts, member) = found
            self.members = [other for other in self.members if other not in parts] + [member]
            del self.joints[joint]


def extract_members(density: np.ndarray, layout: Layout) -> MemberNetwork:
    """Convert the densities of an optimised infill into members, along its skeleton (Zhang and Suen, 1984)."""
    solid = density >= SOLID_DENSITY
    islands = label(solid, connectivity=2)
    solid &= np.bincount(islands.ravel())[islands] >= MIN_ISLAND

    network = _trace_skeleton(skeletonize(solid), layout)
    _connect_to_frame(network)
    network.members = [
        replace(member, coords=tuple(member.line.simplify(SIMPLIFICATION, preserve_topology=False).coords))
        for member in network.members
    ]
    _merge_joints(network)
    _snap_to_frame(network)
    network.members = [member for member in network.members if not _runs_along_frame(member, layout)]
    network.clean_up()
    return network


def remove_redundant_members(network: MemberNetwork) -> MemberNetwork:
    """Remove members from a passing network, the longest first, as long as the wall still passes."""
    for member in sorted(network.members, key=lambda member: -member.line.length):
        candidate = network.without(member)
        analysis = candidate.analyse()
        if analysis and analysis.passes:
            return remove_redundant_members(candidate)
    return network


# ----------------------------------------------------------------------------------------------------------
# Steps of the conversion
# ----------------------------------------------------------------------------------------------------------

Pixel = tuple[int, int]


def _trace_skeleton(skeleton: np.ndarray, layout: Layout) -> MemberNetwork:
    """Read a skeleton of one pixel width as a network. Joints are pixels with other than two neighbours."""
    pixels = {(int(row), int(column)) for row, column in np.argwhere(skeleton)}
    neighbours = {pixel: _neighbours(pixel, pixels) for pixel in pixels}
    joint_pixels = {pixel for pixel in pixels if len(neighbours[pixel]) != 2}
    clusters: list[list[Pixel]] = []  # adjacent joint pixels form one joint
    cluster_of: dict[Pixel, int] = {}
    for pixel in joint_pixels:
        if pixel in cluster_of:
            continue
        clusters.append([])
        stack = [pixel]
        while stack:
            current = stack.pop()
            if current not in cluster_of:
                cluster_of[current] = len(clusters) - 1
                clusters[-1].append(current)
                stack.extend(p for p in neighbours[current] if p in joint_pixels)

    paths: list[list[Pixel]] = []
    visited: set[frozenset[Pixel]] = set()

    def follow(start: Pixel, second: Pixel) -> list[Pixel]:
        """Follow the skeleton to the next joint."""
        path = [start, second]
        visited.add(frozenset(path))
        while path[-1] not in cluster_of:
            onward = [p for p in neighbours[path[-1]] if frozenset((path[-1], p)) not in visited]
            if not onward:
                break
            visited.add(frozenset((path[-1], onward[0])))
            path.append(onward[0])
        return path

    for start in joint_pixels:
        for second in neighbours[start]:
            is_inside_joint = cluster_of.get(second) == cluster_of[start]
            if not is_inside_joint and frozenset((start, second)) not in visited:
                paths.append(follow(start, second))
    for start in pixels:  # rings without a joint are opened at any pixel
        for second in neighbours[start]:
            if start not in cluster_of and frozenset((start, second)) not in visited:
                cluster_of[start] = len(clusters)
                clusters.append([start])
                paths.append(follow(start, second))

    size_x, size_y = layout.width / skeleton.shape[1], layout.height / skeleton.shape[0]

    def position(pixel: Pixel) -> Coordinates:
        return (pixel[1] + 0.5) * size_x, (pixel[0] + 0.5) * size_y

    joints = {i: tuple(np.mean([position(p) for p in cluster], axis=0)) for i, cluster in enumerate(clusters)}
    network = MemberNetwork(layout, joints, [])
    for path in paths:
        start, end = cluster_of[path[0]], cluster_of[path[-1]]
        coords = (joints[start], *(position(pixel) for pixel in path[1:-1]), joints[end])
        if start != end:
            network.members.append(Member(start, end, coords))
        elif len(coords) >= 4:  # a loop is divided at its far end
            far = int(np.argmax([math.dist(point, joints[start]) for point in coords]))
            middle = network.add_joint(coords[far])
            network.members += [
                Member(start, middle, coords[: far + 1]),
                Member(middle, end, coords[far:]),
            ]
    return network


def _neighbours(pixel: Pixel, pixels: set[Pixel]) -> list[Pixel]:
    """Adjacent pixels. Diagonal ones only count if no other pixel connects them."""
    row, column = pixel
    adjacent = [(row, column + 1), (row + 1, column), (row, column - 1), (row - 1, column)]
    found = [p for p in adjacent if p in pixels]
    for d_row, d_column in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        is_connected = (row + d_row, column) in pixels or (row, column + d_column) in pixels
        if (row + d_row, column + d_column) in pixels and not is_connected:
            found.append((row + d_row, column + d_column))
    return found


def _connect_to_frame(network: MemberNetwork) -> None:
    """Divide members where they touch the frame, because the continuum is connected to it there."""
    members = []
    for member in network.members:
        coords = member.coords
        touches = [
            0 < i < len(coords) - 1 and network.distance_to_frame(point) <= CONTACT_DISTANCE
            for i, point in enumerate(coords)
        ]
        cuts = set()
        for is_touching, contact in groupby(range(len(coords)), key=touches.__getitem__):
            if is_touching:
                indices = list(contact)
                cuts |= {indices[0], indices[-1]}
        joint, previous = member.start, 0
        for cut in sorted(cuts):
            next_joint = network.add_joint(network.closest_on_frame(coords[cut]))
            members.append(Member(joint, next_joint, coords[previous : cut + 1]))
            joint, previous = next_joint, cut
        members.append(Member(joint, member.end, coords[previous:]))
    network.members = members


def _merge_joints(network: MemberNetwork) -> None:
    """Merge joints that are close together, and members that become (almost) the same."""
    merged = {joint: joint for joint in network.joints}
    for a, b in combinations(network.joints, 2):
        if merged[a] != merged[b] and math.dist(network.joints[a], network.joints[b]) < MERGE_DISTANCE:
            old, new = merged[a], merged[b]
            merged = {joint: new if target == old else target for joint, target in merged.items()}
    groups: dict[int, list[Coordinates]] = {}
    for joint, target in merged.items():
        groups.setdefault(target, []).append(network.joints[joint])
    network.joints = {target: tuple(np.mean(points, axis=0)) for target, points in groups.items()}
    network.members = [
        replace(member, start=merged[member.start], end=merged[member.end])
        for member in network.members
        if merged[member.start] != merged[member.end]
    ]
    network.move_members_to_joints()

    distinct: list[Member] = []
    for member in network.members:
        if not any(
            set(other.joints) == set(member.joints) and other.line.hausdorff_distance(member.line) < MERGE_DISTANCE
            for other in distinct
        ):
            distinct.append(member)
    network.members = distinct


def _snap_to_frame(network: MemberNetwork) -> None:
    """Move joints near the frame onto it. Loose ends are extended in their own direction if possible."""
    for joint, position in network.joints.items():
        distance = network.distance_to_frame(position)
        if distance <= 1.0:
            continue
        if network.n_members_at(joint) == 1:
            hit = _extend_to_frame(network, joint)
            if hit or distance <= SNAP_DISTANCE:
                network.joints[joint] = hit or network.closest_on_frame(position)
        elif distance <= MERGE_DISTANCE:
            network.joints[joint] = network.closest_on_frame(position)
    network.move_members_to_joints()


def _extend_to_frame(network: MemberNetwork, joint: int) -> Coordinates | None:
    """Where the member that ends at a joint would meet the frame, if it is not too far."""
    member = next(member for member in network.members if joint in member.joints)
    line = (member if member.end == joint else member.reversed()).line
    end = np.array(network.joints[joint])
    behind = np.array(line.interpolate(max(0.0, line.length - 150.0)).coords[0])
    direction = (end - behind) / np.linalg.norm(end - behind)
    frame = box(0, 0, network.layout.width, network.layout.height).exterior
    hit = LineString([end, end + direction * EXTENSION]).intersection(frame)
    points = [part for part in getattr(hit, "geoms", [hit]) if isinstance(part, Point) and not part.is_empty]
    return min(points, key=Point(end).distance).coords[0] if points else None


def _runs_along_frame(member: Member, layout: Layout) -> bool:
    x, y = np.array(member.coords).T
    sides = (np.abs(x), np.abs(layout.width - x), np.abs(y), np.abs(layout.height - y))
    return any((distance <= MERGE_DISTANCE).all() for distance in sides)
