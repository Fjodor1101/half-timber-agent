import numpy as np
import pytest
from shapely import LineString

from halftimber import config
from halftimber.layout import Layout
from halftimber.structure import analyse_wall
from halftimber.topology import TopologyOptimiser


def test_bare_frame_agrees_with_independent_model():
    """The topology optimisation models the same frame with its own finite elements."""
    layout = Layout(4500.0, 3000.0)
    optimiser = TopologyOptimiser(layout)
    displacements = optimiser.displacements(np.zeros(len(optimiser.column)))
    sway = np.abs(displacements[: 2 * optimiser.n_grid : 2]).max()
    analysis = analyse_wall(layout.width, layout.height, [])
    assert sway == pytest.approx(analysis.sway_ratio * layout.height * config.SWAY_LIMIT, rel=1e-3)


def test_wind_directions_mirror_each_other():
    braces = [LineString([(0, 1000), (1500, 3000)]), LineString([(4000, 1000), (2500, 3000)])]
    from_left, from_right = analyse_wall(4000.0, 3000.0, braces).cases
    assert np.abs(from_left.displacements).max() == pytest.approx(np.abs(from_right.displacements).max())
    assert from_left.utilisations.max() == pytest.approx(from_right.utilisations.max())


def test_bracing_stiffens_the_frame():
    braces = [LineString([(0, 1000), (1500, 3000)]), LineString([(4000, 1000), (2500, 3000)])]
    bare, braced = analyse_wall(4000.0, 3000.0, []), analyse_wall(4000.0, 3000.0, braces)
    assert not bare.passes
    assert braced.limit_ratio < 0.1 * bare.limit_ratio


def test_forces_are_in_equilibrium():
    """At mid-height, the posts together carry the gravity load."""
    analysis = analyse_wall(4000.0, 3000.0, [])
    model = analysis.model
    posts = np.abs(model.vectors[:, 0]) < 1e-6
    for case in analysis.cases:
        assert case.compression[posts].sum() == pytest.approx(config.GRAVITY_LOAD * 4000.0, rel=1e-6)
