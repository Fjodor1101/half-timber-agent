import pytest

from common import all_layouts, load_agent, read_results, read_stock
from halftimber.design import design_wall

PUBLISHED = read_results("agent")


@pytest.mark.parametrize("result", PUBLISHED[::1300])
def test_reproduces_published_walls(result):
    design = design_wall(load_agent(), all_layouts()[result["layout"]], read_stock(result["stock"]))
    assert design.passes == result["passes"]
    assert len(design.braces) == len(result["branches"])
    assert design.timber == pytest.approx(result["timber"], abs=1)
