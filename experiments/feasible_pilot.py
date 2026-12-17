"""Tuning of the feasibility-preserving GA. Run: python experiments/feasible_pilot.py

Tries every combination of swaps per child and reassign probability on
release_week, with pilot seeds 100-109 (never the experiment seeds 0-29) and the
full budget. Population and crossover probability stay at the frozen values. The
original GA runs with the same seeds as a reference.

Rule, fixed before the runs: the combination with the highest mean f wins.

Writes to results/:
- feasible_pilot.csv        one row per run
- feasible_pilot_stats.csv  mean per configuration, best first

Besides the final metrics, it records for every run:
- valid_child_share  share of the evaluations, after the initial population,
                     spent on schedules that break no hard rule
- first_valid        evaluations used when the first such schedule was scored
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.feasible_ga import run_ga_feasible  # noqa: E402
from src.fitness import evaluate_batch  # noqa: E402
from src.ga import POP_SIZE, run_ga  # noqa: E402
from src.instance import load_instance  # noqa: E402
from src.run_result import BUDGET  # noqa: E402

SEEDS = list(range(100, 110))
SWAPS = [1, 2, 3, 5]
REASSIGN_PROBS = [0.1, 0.5, 1.0]
METRICS = ["f", "C", "K", "O", "V_double", "V_avail", "unfilled",
           "frac_meeting_skill", "peak_shortfall"]  # fmt: skip


def one_run(job):
    """Run one configuration with one seed and return a row of results."""
    n_swaps, reassign_prob, seed, budget = job
    inst = load_instance(ROOT / "data" / "instances" / "release_week.npz")
    valid = []  # for every schedule scored, in order: does it break no rule?

    def fitness(X, inst):  # the normal fitness, but it also notes who was valid
        scores = evaluate_batch(X, inst)
        valid.extend(scores["P"] == 0)
        return scores

    if n_swaps is None:
        config, result = "original GA", run_ga(inst, budget, seed, fitness=fitness)
    else:
        config = "feasible GA"
        result = run_ga_feasible(
            inst, budget, seed, n_swaps=n_swaps, reassign_prob=reassign_prob, fitness=fitness
        )
    return {
        "config": config, "n_swaps": n_swaps, "reassign_prob": reassign_prob, "seed": seed,
        "valid_child_share": np.mean(valid[POP_SIZE:]),
        "first_valid": np.argmax(valid) + 1 if any(valid) else None,
    } | {m: result.metrics[m] for m in METRICS}  # fmt: skip


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--seeds", type=int, default=len(SEEDS), help="use the first n pilot seeds")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)

    settings = [(None, None)] + [(s, p) for s in SWAPS for p in REASSIGN_PROBS]
    jobs = [(s, p, seed, args.budget) for s, p in settings for seed in SEEDS[: args.seeds]]
    # Runs are independent and seeded, so running them in parallel changes nothing.
    with ProcessPoolExecutor() as pool:
        runs = pd.DataFrame(pool.map(one_run, jobs))
    runs.to_csv(args.out / "feasible_pilot.csv", index=False)

    groups = runs.groupby(["config", "n_swaps", "reassign_prob"], dropna=False)
    stats = groups.agg(
        runs=("f", "size"), f_mean=("f", "mean"), f_std=("f", "std"), f_min=("f", "min"),
        C_mean=("C", "mean"), K_mean=("K", "mean"), unfilled_mean=("unfilled", "mean"),
        valid_child_share=("valid_child_share", "mean"), first_valid=("first_valid", "mean"),
    )  # fmt: skip
    stats = stats.sort_values("f_mean", ascending=False).reset_index()
    stats.to_csv(args.out / "feasible_pilot_stats.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(stats.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
