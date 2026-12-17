"""Greedy and exact baselines. Run: python experiments/run_baselines.py

Runs both on the two instances and compares them with the saved 30 runs of the
original GA and of the GA with feasibility-preserving operators (no GA is rerun).
Neither baseline is random, so each has one result per instance.

Writes results/baselines.csv, one row per instance and method:
- f, C, K, ...   the schedule's metrics (for the GAs: the mean of 30 runs)
- seconds        time per run
- gap_percent    how far f is below the optimum, in percent of the optimum
- beats_greedy   GA runs out of 30 with a higher f than greedy
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.exact import solve_exact  # noqa: E402
from src.fitness import evaluate  # noqa: E402
from src.greedy import run_greedy  # noqa: E402
from src.instance import load_instance  # noqa: E402

INSTANCES = ["ordinary_week", "release_week"]
BASELINES = {
    "exact": solve_exact,
    "greedy": run_greedy,  # hardest slots first: the greedy baseline we report
    "greedy_time_order": lambda inst: run_greedy(inst, hard_first=False),
}
GA_FILES = {
    "ga": ROOT / "results" / "final_metrics.csv",
    "ga_feasible": ROOT / "results" / "feasible_ga" / "final_metrics.csv",
}
METRICS = ["f", "C", "K", "O", "V_double", "V_avail", "unfilled",
           "frac_meeting_skill", "peak_shortfall"]  # fmt: skip
TOLERANCE = 1e-9  # smaller differences in f are rounding, not a better schedule


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    ga_runs = {method: pd.read_csv(path) for method, path in GA_FILES.items()}

    rows = []
    for name in INSTANCES:
        inst = load_instance(ROOT / "data" / "instances" / f"{name}.npz")
        f = {}
        for method, solve in BASELINES.items():
            start = time.perf_counter()
            x = solve(inst)
            seconds = time.perf_counter() - start
            m = evaluate(x, inst)  # the same evaluate as every other method
            f[method] = m["f"]
            rows.append({"instance": name, "method": method, "runs": 1, "seconds": seconds}
                        | {key: m[key] for key in METRICS})  # fmt: skip

        for method, runs in ga_runs.items():
            runs = runs[(runs["instance"] == name) & (runs["method"] == method)]
            assert runs["f"].max() <= f["exact"] + TOLERANCE, "a GA run beat the optimum"
            rows.append({"instance": name, "method": method, "runs": len(runs),
                         "seconds": runs["seconds"].mean()}
                        | runs[METRICS].mean().to_dict()
                        | {"f_std": runs["f"].std(), "f_min": runs["f"].min(),
                           "f_max": runs["f"].max(),
                           "beats_greedy": (runs["f"] > f["greedy"] + TOLERANCE).sum()})  # fmt: skip

    table = pd.DataFrame(rows)
    best = table[table["method"] == "exact"].set_index("instance")["f"]
    optimum = table["instance"].map(best)
    table["gap_percent"] = 100 * (optimum - table["f"]) / optimum
    table["beats_greedy"] = table["beats_greedy"].astype("Int64")  # whole numbers, blank if none
    table.to_csv(args.out / "baselines.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
