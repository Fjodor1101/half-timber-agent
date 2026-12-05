"""Constants of the design task.

Lengths are in mm and forces in N throughout the package, unless a name says otherwise.
"""

from typing import NamedTuple


class Section(NamedTuple):
    """Rectangular cross-section. The depth lies in the plane of the wall."""

    width: float
    depth: float

    @property
    def area(self) -> float:
        return self.width * self.depth

    @property
    def section_modulus(self) -> float:
        return self.width * self.depth**2 / 6

    @property
    def second_moment(self) -> float:
        return self.width * self.depth**3 / 12


# Timber: oak, with the characteristic strengths of class D30 (EN 338). The modulus of elasticity is
# reduced to account for the heterogeneity of natural branches.
FRAME_SECTION = Section(width=120, depth=160)
BRACE_SECTION = Section(width=80, depth=120)
E_MODULUS = 9_000.0  # N/mm²
BENDING_STRENGTH = 30.0  # N/mm²
TENSION_STRENGTH = 18.0  # N/mm²
COMPRESSION_STRENGTH = 23.0  # N/mm²
JOINT_STIFFNESS = 50e6  # Nmm/rad (50 kNm/rad), every timber joint

# Loads per mm of member.
GRAVITY_LOAD = 6.25  # N/mm on the top beam
WIND_PRESSURE = 10 / 3  # N/mm on the windward post
WIND_SUCTION = 5 / 3  # N/mm on the leeward post

# Deflection limits, as a fraction of the frame height, the frame width and the brace's own chord.
SWAY_LIMIT = 1 / 300
SAG_LIMIT = 1 / 400
BRACE_LIMIT = 1 / 300

# Placement rules.
N_STATIONS = 17  # connection points per member, evenly spaced, including both ends
JOINT_CLEARANCE = 200.0  # between a new joint and any existing one
WINDOW_CLEARANCE = 50.0  # between a piece and any window
MIN_PIECE_LENGTH = 500.0  # also the shortest offcut that returns to the stock
MIN_CELL_AREA = 100_000.0  # mm² (0.1 m²)

# Episode limits.
MAX_BRACES = 25
MAX_STEPS = 50  # including failed attempts
MAX_ATTEMPTS = 4  # failed attempts after which a branch is discarded

# Points closer together than this are one node of the structural model.
NODE_TOLERANCE = 1.0
