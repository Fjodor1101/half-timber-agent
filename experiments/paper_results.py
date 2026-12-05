"""Print the results reported in the evaluation section of the paper, from the files in results/."""

import numpy as np
import pandas as pd

from common import RESULTS, all_layouts, n_long_branches, read_results, read_stock

WALL = ["stock", "layout"]


def load_results(name: str) -> pd.DataFrame:
    """Results of an experiment, with a description of every layout and stock."""
    results = pd.DataFrame(read_results(name))
    results["width"] = [all_layouts()[name].width / 1000 for name in results["layout"]]
    results["n_windows"] = [len(all_layouts()[name].windows) for name in results["layout"]]
    if "stock" in results:
        results["n_long"] = results["stock"].map({stock: n_long_branches(stock) for stock in set(results["stock"])})
    return results


def load_topology_reference() -> pd.Series:
    """For every layout, the least timber with which topology optimisation found a passing wall."""
    return load_results("topology").groupby("layout")["timber"].min()


def limit_ratios(agent: pd.DataFrame) -> pd.DataFrame:
    """Limit ratio of every wall (rows) after every brace (columns, from 1), empty once the wall is finished."""
    ratios = pd.DataFrame(agent["limit_ratio_after_brace"].tolist(), index=agent.index, dtype=float)
    return ratios.rename(columns=lambda column: column + 1)


def main() -> None:
    agent = load_results("agent")
    agent["reference"] = agent["layout"].map(load_topology_reference())
    report_training()
    report_pass_rates(agent)
    report_baselines(agent)
    report_topology_comparison(agent)
    report_construction(agent)
    report_best_of_n(agent)


def report(label: str, value: float | pd.Series, digits: int = 1, unit: str = "") -> None:
    values = value if isinstance(value, pd.Series) else pd.Series([value])
    print(f"  {label}: " + " | ".join(f"{number:.{digits}f}{unit}" for number in values))


def report_rate(label: str, value: float | pd.Series) -> None:
    report(label, 100 * value, unit=" %")


def report_training() -> None:
    training = pd.read_csv(RESULTS / "training.csv", dtype={"windows": str}).set_index(["windows", "steps"])
    print("\nTraining: monitoring set")
    steps = [0, 1_000_000, 6_020_000]
    report("pass rate without windows, after 0, 1 and 6 M steps", training.loc["0"].loc[steps, "pass_rate"], 1, " %")
    report("timber without windows, after 0, 1 and 6 M steps", training.loc["0"].loc[steps, "timber"], 1, " m")
    steps = [6_020_000, 6_520_000]
    report(
        "pass rate of all walls, 0 and 0.5 M steps into stage 2", training.loc["all"].loc[steps, "pass_rate"], 0, " %"
    )


def report_pass_rates(agent: pd.DataFrame) -> None:
    print(f"\nPass rate on {len(agent)} walls")
    report_rate("all", agent["passes"].mean())
    report("95 % confidence interval", bootstrap_interval(agent), unit=" %")
    report_rate("3, 4.5 and 6 m wide", agent.groupby("width")["passes"].mean())
    report_rate("0, 1 and 2 windows", agent.groupby("n_windows")["passes"].mean())
    wide = agent[agent["width"] == 6]
    report_rate("6 m wide, 0 to 4 long branches", wide.groupby("n_long")["passes"].mean())
    two_windows = wide[wide["n_windows"] == 2]
    report_rate("6 m wide with two windows, 0 to 4 long branches", two_windows.groupby("n_long")["passes"].mean())
    bow = {stock: np.median([branch.relative_bow for branch in read_stock(stock)]) for stock in set(agent["stock"])}
    thirds = pd.qcut(pd.Series(bow), 3, labels=False)
    report_rate(
        "from the straightest to the most crooked third", agent.groupby(agent["stock"].map(thirds))["passes"].mean()
    )


def bootstrap_interval(agent: pd.DataFrame, n_samples: int = 2000) -> pd.Series:
    """Confidence interval of the pass rate, resampling both stocks and layouts."""
    passes = agent.pivot(index="stock", columns="layout", values="passes").to_numpy()
    n_stocks, n_layouts = passes.shape
    rng = np.random.default_rng(0)
    rates = []
    for _ in range(n_samples):
        stocks, layouts = rng.integers(0, n_stocks, n_stocks), rng.integers(0, n_layouts, n_layouts)
        rates.append(100 * passes[np.ix_(stocks, layouts)].mean())
    return pd.Series(np.percentile(rates, [2.5, 97.5]))


def report_baselines(agent: pd.DataFrame) -> None:
    random = load_results("random").merge(agent[[*WALL, "passes"]], on=WALL)
    random["random_passes"] = [any(timbers) for timbers in random["timber_of_attempts"]]
    print(f"\nRandom placement on {len(random)} walls")
    report_rate("pass rate", random["random_passes"].mean())
    report_rate("6 m wide: random placement, agent", random[random["width"] == 6][["random_passes", "passes"]].mean())

    greedy = load_results("greedy").pivot(index=WALL, columns="rule", values="timber")
    agent = agent.set_index(WALL).loc[greedy.index]
    print(f"\nGreedy placement on {len(greedy)} walls")
    report_rate("pass rate: largest gain per metre, stiffest placement", greedy.notna().mean())
    report_rate("pass rate of the agent", agent["passes"].mean())
    report("timber of the better rule, relative to the agent", (greedy.min(axis=1) / agent["timber"]).median(), 2)


def report_topology_comparison(agent: pd.DataFrame) -> None:
    reference = load_topology_reference()
    width = reference.index.map(lambda name: all_layouts()[name].width)
    print("\nComparison with topology optimisation (3, 4.5 and 6 m wide)")
    report("timber of the reference", reference.groupby(width).median() / 1000, unit=" m")
    passing = agent[agent["passes"]]
    ratio = passing["timber"] / passing["reference"]
    report("timber of the agent, relative to the reference", ratio.groupby(passing["width"]).median(), 2)
    report_rate("walls at or below the reference", (ratio <= 1).groupby(passing["width"]).mean())
    lean_ratio = passing["timber_without_redundant"] / passing["reference"]
    report("without redundant braces", lean_ratio.groupby(passing["width"]).median(), 2)
    report("without redundant braces, 0 to 4 long branches", lean_ratio.groupby(passing["n_long"]).median(), 2)


def report_construction(agent: pd.DataFrame) -> None:
    ratios, width, passes = limit_ratios(agent), agent["width"], agent["passes"]
    reductions = 1 - ratios / ratios.shift(axis=1)
    print("\nHow the agent builds a wall (3, 4.5 and 6 m wide)")
    for n in (1, 2):
        report(f"limit ratio after brace {n}", ratios.ffill(axis=1)[n].groupby(width).median())
    for n in (3, 4, 10):
        report_rate(f"reduction by brace {n}", reductions[n].groupby(width).median())
    wide = reductions[width == 6].stack().dropna()
    report_rate("6 m: braces after the first that reduce it by less than 5 %", (wide < 0.05).mean())

    types = agent.assign(type=[types[2:] for types in agent["brace_types"]]).explode("type")
    shares = types.groupby("width")["type"].value_counts(normalize=True).unstack()
    for kind in ("corner", "prop", "tie"):
        report_rate(f"share of {kind} braces from the third on", shares[kind])

    is_last = ratios.shift(-1, axis=1).isna()
    passes_early = ((ratios <= 1) & ~is_last).any(axis=1)
    report("walls that were continued after they passed", (passes_early & passes).sum(), 0, f" of {passes.sum()}")
    report("final limit ratio of passing walls", ratios.ffill(axis=1)[passes].iloc[:, -1].groupby(width).median(), 2)
    n_used = agent["branches"].map(lambda branches: len(set(branches)))
    report("branches used in passing walls", n_used[passes].groupby(width).median(), 0)
    report_rate("passing walls with an offcut", agent["is_offcut"].map(any)[passes].groupby(width).mean())


def report_best_of_n(agent: pd.DataFrame) -> None:
    best = load_results("best_of_n").merge(
        agent[[*WALL, "timber", "passes", "reference"]], on=WALL, suffixes=("", "_single")
    )
    print(f"\nBest of 128 designs on {len(best)} walls")
    report_rate(
        "pass rate: single design, best of 128", pd.Series([best["passes"].mean(), best["timber"].notna().mean()])
    )
    reduction = 1 - best["timber"] / best["timber_single"]
    report_rate("reduction of timber", reduction[best["passes"]].median())
    ratio = best["timber"] / best["reference"]
    report("timber relative to the topology reference (3, 4.5 and 6 m)", ratio.groupby(best["width"]).median(), 2)

    speed = load_results("speed").groupby("width")[["seconds", "seconds_best_of_128"]].median()
    report("time per design", speed["seconds"], 2, " s")
    report("time for the best of 128", speed["seconds_best_of_128"], 0, " s")


if __name__ == "__main__":
    main()
