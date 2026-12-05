"""Reference walls without stock constraints, from topology optimisation.

For each of the 63 test layouts, the infill is optimised for ten amounts of material. Every result is converted into
members, and redundant members are removed. Writes results/topology.jsonl.
"""

import argparse
from itertools import product

from common import all_layouts, run
from halftimber.topology import TopologyOptimiser, extract_members, remove_redundant_members

# Total brace length, relative to the perimeter of the frame
MATERIAL = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 1.2, 1.5)


def optimise_layout(job: tuple[str, float]) -> dict:
    name, material = job
    layout = all_layouts()[name]
    brace_length = material * 2 * (layout.width + layout.height)
    network = extract_members(TopologyOptimiser(layout).optimise(brace_length), layout)
    analysis = network.analyse()
    result = {"layout": name, "material": material, "passes": analysis is not None and analysis.passes}
    if result["passes"]:
        network = remove_redundant_members(network)
        result["timber"] = round(network.timber)
        result["members"] = [[[round(x), round(y)] for x, y in line.coords] for line in network.lines]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    run(optimise_layout, product(all_layouts(), MATERIAL), "topology", args.processes)
