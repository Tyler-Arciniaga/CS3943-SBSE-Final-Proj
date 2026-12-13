"""Population size and crossover sweep (supplements the S4 pilot).
Run: python experiments/tuning_sweep.py

The S4 pilot (pilot.py) changed one setting at a time with only 3 seeds. This
sweep gives population size and crossover probability more data: every value
listed below, 10 seeds each, on release_week, with everything else at the
frozen configuration and the full budget B.

Seeds 100-109 are pilot seeds, never the experiment seeds 0-29, so tuning does
not see the runs it is judged on.

Writes to results/:
- tuning_sweep.csv        one row per run (setting, value, seed, metrics, time)
- tuning_sweep_stats.csv  per value: mean and std of f, and a Mann-Whitney U test
                          and A12 against the frozen value (A12 > 0.5 = this value
                          gave higher f than the frozen one)
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from experiments.analyze import a12, magnitude  # noqa: E402
from src.ga import CROSSOVER_PROB, POP_SIZE, run_ga  # noqa: E402
from src.instance import load_instance  # noqa: E402
from src.run_result import BUDGET  # noqa: E402

SEEDS = list(range(100, 110))
# setting name -> (run_ga argument, values to try). The frozen value is included.
SWEEPS = {
    "population": ("pop_size", [20, 50, 100, 200, 400]),
    "crossover_prob": ("crossover_prob", [0.1, 0.5, 0.9, 1.0]),
}
FROZEN = {"population": POP_SIZE, "crossover_prob": CROSSOVER_PROB}
METRICS = ["f", "C", "K", "unfilled", "frac_meeting_skill", "peak_shortfall"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--budget", type=int, default=BUDGET,
                        help="evaluations per run; a multiple of every population size")
    parser.add_argument("--seeds", type=int, default=len(SEEDS), help="use the first n pilot seeds")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    seeds, out = SEEDS[: args.seeds], args.out
    inst = load_instance(ROOT / "data" / "instances" / "release_week.npz")

    rows = []
    for setting, (argument, values) in SWEEPS.items():
        for value in values:
            for seed in seeds:
                start = time.time()
                result = run_ga(inst, args.budget, seed, **{argument: value})
                rows.append({"setting": setting, "value": value, "seed": seed,
                             "seconds": time.time() - start}
                            | {m: result.metrics[m] for m in METRICS})  # fmt: skip
            print(f"done: {setting} = {value}")
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "tuning_sweep.csv", index=False)

    # Compare every value with the frozen one, on the final best fitness f.
    stats = []
    for setting, group in runs.groupby("setting", sort=False):
        frozen = group[group["value"] == FROZEN[setting]]["f"].to_numpy()
        for value, g in group.groupby("value"):
            f = g["f"].to_numpy()
            is_frozen = value == FROZEN[setting]
            p = 1.0 if is_frozen else mannwhitneyu(f, frozen, alternative="two-sided").pvalue
            effect = a12(f, frozen)
            stats.append({
                "setting": setting, "value": value, "frozen": is_frozen, "runs": len(f),
                "f_mean": f.mean(), "f_std": f.std(ddof=1),
                "C_mean": g["C"].mean(), "K_mean": g["K"].mean(),
                "unfilled_mean": g["unfilled"].mean(), "seconds_mean": g["seconds"].mean(),
                "p_vs_frozen": p, "A12_vs_frozen": effect, "effect": magnitude(effect),
            })  # fmt: skip
    stats = pd.DataFrame(stats)
    stats.to_csv(out / "tuning_sweep_stats.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(stats.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
