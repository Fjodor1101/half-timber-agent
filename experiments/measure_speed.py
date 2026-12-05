"""Measure how long the agent takes to design a wall. Run it on an otherwise idle computer.

Writes results/speed.jsonl.
"""

import json
import time

from common import RESULTS, all_layouts, load_agent, read_stock, stocks_per_group
from halftimber.design import best_design, design_wall

N_DESIGNS = 128

if __name__ == "__main__":
    agent = load_agent()
    design_wall(agent, all_layouts()["3x3_w0"], read_stock(stocks_per_group(1)[0]))  # warm-up
    with (RESULTS / "speed.jsonl").open("w", newline="\n") as file:
        for name in ("3x3_w0", "4.5x3_w0", "6x3_w0"):
            layout = all_layouts()[name]
            for i, stock in enumerate(stocks_per_group(4)):
                start = time.perf_counter()
                design_wall(agent, layout, read_stock(stock))
                result = {"stock": stock, "layout": name, "seconds": round(time.perf_counter() - start, 3)}
                if i % 10 == 0:
                    start = time.perf_counter()
                    best_design(agent, layout, read_stock(stock), N_DESIGNS)
                    result[f"seconds_best_of_{N_DESIGNS}"] = round(time.perf_counter() - start, 1)
                file.write(json.dumps(result) + "\n")
