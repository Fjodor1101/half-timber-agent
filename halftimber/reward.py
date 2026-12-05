"""Reward of the design task.

The reward at the end of an episode ranks walls: every wall that passes scores above every wall that fails, passing
walls score higher the less timber they use, and failing walls the closer they are to the limits.
"""

import math

INVALID_PLACEMENT = -0.25
EMPTY_WALL = -2.0  # also for walls that cannot be analysed
DISCOUNT = 0.99  # must equal the discount factor of the training algorithm

DISPLACEMENT_LIMIT = 10.0  # mm, the equivalent displacement of a wall that is exactly at its limits
DISPLACEMENT_CAP = 500.0


def stiffness_score(displacement: float) -> float:
    """S in Eq. 1: every halving of the displacement is worth about the same. Zero at 500 mm and above."""
    return math.log((1.0 + DISPLACEMENT_CAP / 2.0) / (1.0 + min(displacement, DISPLACEMENT_CAP) / 2.0))


def progress(limit_ratio: float) -> float:
    """P in Eq. 2: progress towards the displacement limits, from 0 to 1."""
    displacement = DISPLACEMENT_LIMIT * limit_ratio
    return stiffness_score(max(displacement, DISPLACEMENT_LIMIT)) / stiffness_score(DISPLACEMENT_LIMIT)


def potential(limit_ratio: float) -> float:
    """Potential of a wall under construction. Its changes are added to the reward of every step."""
    return 2.0 * progress(limit_ratio)


def reference_length(width: float, height: float) -> float:
    """Brace length that earns no timber bonus: 25 m for a 4 x 3 m frame, proportional to the perimeter."""
    return 25_000.0 * (2.0 * (width + height)) / 14_000.0


def final_reward(limit_ratio: float, utilisation: float, timber: float, reference: float) -> float:
    """Reward for a finished wall with the given total brace length."""
    if limit_ratio > 1.0 or utilisation > 1.0:
        overload = min(max(utilisation - 1.0, 0.0), 1.0)
        return max(-1.5 + 2.0 * progress(limit_ratio) - overload, -1.9)
    if timber > reference:
        return 1.0 - 0.4 * (1.0 - math.exp(-(timber - reference) / reference))
    return 1.0 + 3.0 * (1.0 - timber / reference)
