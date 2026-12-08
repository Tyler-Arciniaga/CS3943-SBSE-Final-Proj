"""Pilot runs on release_week (spec step S4). Run: python experiments/pilot.py

Compares the frozen GA configuration with variants that change ONE setting, plus
random search, and checks whether cost (K) and overtime (O) improve during GA
runs. Pilot seeds are 100-102 so the experiment seeds (0-29) are never used for
tuning. Writes results/pilot.csv.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.fitness import evaluate  # noqa: E402
from src.ga import POP_SIZE, run_ga  # noqa: E402
from src.instance import load_instance  # noqa: E402
from src.random_search import run_feasible_random_search, run_random_search  # noqa: E402
from src.run_result import BUDGET  # noqa: E402

SEEDS = [100, 101, 102]
# name -> settings that differ from the frozen configuration
VARIANTS = {
    "frozen": {},
    "swap only (no reassign)": {"reassign_prob": 0.0},
    "reassign_prob 0.5": {"reassign_prob": 0.5},
    "3 swaps": {"n_swaps": 3},
    "10 swaps": {"n_swaps": 10},
    "pop 20": {"pop_size": 20},
    "pop 100": {"pop_size": 100},
    "crossover 0.5": {"crossover_prob": 0.5},
    "budget 20000": {"budget": 20_000},
    "budget 200000": {"budget": 200_000},
    "S3 starting values": {"budget": 20_000, "pop_size": 100, "n_swaps": 3, "reassign_prob": 0.0},
}
METRICS = ["f", "C", "K", "O", "V_double", "V_avail", "unfilled", "frac_meeting_skill", "peak_shortfall"]


def row(name, seed, result, seconds):
    return {"config": name, "seed": seed, "evals": result.n_evals, "seconds": seconds} | {
        key: result.metrics[key] for key in METRICS
    }


def main():
    inst = load_instance(ROOT / "data" / "instances" / "release_week.npz")
    rows = []

    for name, settings in VARIANTS.items():
        for seed in SEEDS:
            start = time.time()
            result = run_ga(inst, seed=seed, **({"budget": BUDGET} | settings))
            rows.append(row(name, seed, result, time.time() - start))
        print("done:", name)
    baselines = {"random search": run_random_search, "feasible random": run_feasible_random_search}
    for name, run in baselines.items():
        for seed in SEEDS:
            start = time.time()
            result = run(inst, BUDGET, seed)
            rows.append(row(name, seed, result, time.time() - start))

    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results" / "pilot.csv", index=False)
    print("\nMean over seeds", SEEDS)
    means = table.groupby("config", sort=False)[METRICS + ["seconds"]].mean()
    print(means.round(3).to_string())

    # Do K and O improve while the GA runs? Follow the best schedule (seed 100).
    print("\nBest schedule during one frozen-configuration run (seed 100)")
    show_at = [1, 10, 50, 100, 200, 400, 1000, BUDGET // POP_SIZE]  # generations

    def log(generation, best_x):
        if generation in show_at:
            m = evaluate(best_x, inst)
            print(
                f"gen {generation:5d}  evals {generation * POP_SIZE:6d}  f {m['f']:9.4f}  "
                f"C {m['C']:6.0f}  K {m['K']:6.0f}  O {m['O']:3.0f}  "
                f"violations {m['V_double'] + m['V_avail']:3.0f}  unfilled {m['unfilled']:3.0f}"
            )

    run_ga(inst, BUDGET, seed=100, on_generation=log)


if __name__ == "__main__":
    main()
