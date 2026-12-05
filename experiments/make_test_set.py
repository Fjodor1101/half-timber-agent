"""Generate the test set in data/test: 250 stocks and 63 layouts."""

import json

import numpy as np

from common import ROOT, TEST_SET
from halftimber.layout import Window, sample_windows
from halftimber.stock import StockGenerator, load_stock, save_polylines

STOCKS_PER_GROUP = 50  # for each number of long branches
LAYOUTS_PER_GROUP = 10  # for each frame, with one and with two windows
WIDTHS, HEIGHT = (3000, 4500, 6000), 3000


def make_stocks() -> None:
    pool = load_stock(ROOT / "data" / "training" / "branches.obj")
    rng = np.random.default_rng(8000)
    for n_long in range(5):
        generator = StockGenerator(pool, long_branch_odds=tuple(np.eye(5)[n_long]))
        for i in range(STOCKS_PER_GROUP):
            stock = [branch.coords for branch in generator.sample(rng)]
            save_polylines(TEST_SET / "stocks" / f"stock_k{n_long}_{i:02d}.obj", stock)


def make_layouts() -> None:
    layouts = []
    for frame, width in enumerate(WIDTHS):
        name = f"{width / 1000:g}x{HEIGHT / 1000:g}"
        layouts.append({"name": f"{name}_w0", "width": width, "height": HEIGHT, "windows": []})
        for n_windows in (1, 2):
            for i in range(LAYOUTS_PER_GROUP):
                windows = draw_windows(width, n_windows, seed=[8100, frame, n_windows, i])
                name_with_windows = f"{name}_w{n_windows}_{i:02d}"
                layouts.append({"name": name_with_windows, "width": width, "height": HEIGHT, "windows": windows})
    lines = ",\n".join(f"  {json.dumps(layout)}" for layout in layouts)
    (TEST_SET / "layouts.json").write_text(f"[\n{lines}\n]\n", encoding="utf-8", newline="\n")


def draw_windows(width: float, n_windows: int, seed: list[int]) -> tuple[Window, ...]:
    """Draw windows until the requested number fits."""
    attempt = 0
    while True:
        windows = sample_windows(width, HEIGHT, n_windows, np.random.default_rng([*seed, attempt]))
        if len(windows) == n_windows:
            return windows
        attempt += 1


if __name__ == "__main__":
    (TEST_SET / "stocks").mkdir(parents=True, exist_ok=True)
    make_stocks()
    make_layouts()
