import pytest
from shapely import box, unary_union


def test_cells_fill_the_frame(wall):
    layout = wall.layout
    assert len(wall.graph.cells) == 1 + len(wall.braces)
    assert sum(cell.polygon.area for cell in wall.graph.cells.values()) == pytest.approx(layout.width * layout.height)


def test_cells_are_what_the_braces_enclose(wall):
    """Cutting the frame area along the braces gives the same cells as the graph."""
    braces = unary_union([brace.buffer(0.01) for brace in wall.braces])
    areas = box(0, 0, wall.layout.width, wall.layout.height).difference(braces).geoms
    assert len(areas) == len(wall.graph.cells)
    for cell in wall.graph.cells.values():
        assert any(cell.polygon.symmetric_difference(area).area < 1e-3 * cell.polygon.area for area in areas)


def test_members_connect_their_joints(wall):
    for member in wall.graph.members.values():
        start, end = wall.graph.joints[member.start], wall.graph.joints[member.end]
        assert member.coords[0] == pytest.approx([start.x, start.y])
        assert member.coords[-1] == pytest.approx([end.x, end.y])
