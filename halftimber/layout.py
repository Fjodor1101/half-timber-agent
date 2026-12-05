"""Wall layouts: a rectangular frame with up to two windows."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAX_WINDOWS = 2
WIDTH_RANGE = (2000.0, 6000.0)
HEIGHT_RANGE = (2400.0, 3600.0)

WINDOW_SIDE = (600.0, 1500.0)
WINDOW_MARGIN = 300.0  # between a window and the frame or another window
MAX_WINDOW_SHARE = 0.35  # of the frame area, all windows together
MIN_WIDTH_FOR_TWO_WINDOWS = 3000.0

Window = tuple[float, float, float, float]  # left, bottom, right, top


@dataclass(frozen=True)
class Layout:
    """A frame, measured between the centrelines of its members, and its windows."""

    width: float
    height: float
    windows: tuple[Window, ...] = ()
    name: str = ""


def load_layouts(path: str | Path) -> list[Layout]:
    """Read layouts from a JSON file."""
    return [
        Layout(
            width=float(item["width"]),
            height=float(item["height"]),
            windows=tuple(tuple(window) for window in item["windows"]),
            name=item["name"],
        )
        for item in json.loads(Path(path).read_text(encoding="utf-8"))
    ]


def sample_layout(rng: np.random.Generator, window_odds: tuple[float, ...]) -> Layout:
    """Draw a frame and its windows. ``window_odds`` are the odds of 0, 1 and 2 windows."""
    width = round(rng.uniform(*WIDTH_RANGE))
    height = round(rng.uniform(*HEIGHT_RANGE))
    n_windows = int(rng.choice(len(window_odds), p=window_odds))
    return Layout(float(width), float(height), sample_windows(width, height, n_windows, rng))


def sample_windows(width: float, height: float, n_windows: int, rng: np.random.Generator) -> tuple[Window, ...]:
    """Draw windows that fit the frame, or fewer of them if ``n_windows`` do not fit."""
    if width < MIN_WIDTH_FOR_TWO_WINDOWS:
        n_windows = min(n_windows, 1)
    max_width = min(WINDOW_SIDE[1], 0.5 * width)
    max_height = min(WINDOW_SIDE[1], 0.6 * height)
    for n in range(n_windows, 0, -1):
        for _ in range(50):
            windows = []
            for _ in range(n):
                w = rng.uniform(WINDOW_SIDE[0], max_width)
                h = rng.uniform(WINDOW_SIDE[0], max_height)
                x = rng.uniform(WINDOW_MARGIN, width - WINDOW_MARGIN - w)
                y = rng.uniform(WINDOW_MARGIN, height - WINDOW_MARGIN - h)
                windows.append((round(x), round(y), round(x + w), round(y + h)))
            if _windows_fit(width, height, windows):
                return tuple(sorted(windows))
    return ()


def _windows_fit(width: float, height: float, windows: list[Window], tolerance: float = 1.0) -> bool:
    """Whether the windows keep their distance from each other and leave enough of the frame closed."""
    for i, (left, bottom, right, top) in enumerate(windows):
        for other_left, other_bottom, other_right, other_top in windows[:i]:
            gap_x = max(other_left - right, left - other_right, 0.0)
            gap_y = max(other_bottom - top, bottom - other_top, 0.0)
            if np.hypot(gap_x, gap_y) < WINDOW_MARGIN - tolerance:
                return False
    area = sum((right - left) * (top - bottom) for left, bottom, right, top in windows)
    return area <= MAX_WINDOW_SHARE * width * height + tolerance
