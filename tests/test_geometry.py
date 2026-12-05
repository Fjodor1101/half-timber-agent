import numpy as np
import pytest
from shapely import LineString

from halftimber.geometry import Branch, cut_piece

X = np.linspace(0, 2000, 41)
CURVED = Branch(np.column_stack([X, 150 * np.sin(np.pi * X / 2000)]))


def test_piece_spans_exactly_between_two_points():
    start, end = np.array([100.0, 200.0]), np.array([900.0, 1300.0])
    piece, offcut = cut_piece(CURVED, start, end, flip=False)
    assert piece.coords[0] == tuple(start)
    assert piece.coords[-1] == tuple(end)
    total = piece.length + LineString(offcut).length
    assert total == pytest.approx(LineString(CURVED.coords).length)


def test_flip_mirrors_the_piece():
    start, end = np.array([0.0, 0.0]), np.array([1500.0, 0.0])
    piece, flipped = (np.array(cut_piece(CURVED, start, end, flip)[0].coords) for flip in (False, True))
    assert flipped == pytest.approx(piece * [1, -1])


def test_short_branch_cannot_span_a_long_distance():
    assert cut_piece(CURVED, np.array([0.0, 0.0]), np.array([2100.0, 0.0]), flip=False) is None


def test_branch_is_aligned_with_its_chord():
    angle = 0.7
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    branch = Branch.from_points(CURVED.coords @ rotation.T + [300, -400])
    assert branch.chord == pytest.approx(CURVED.chord)
    assert branch.relative_bow == pytest.approx(CURVED.relative_bow)
    assert branch.coords[0] == pytest.approx([0, 0])
    assert branch.coords[-1, 1] == pytest.approx(0)
