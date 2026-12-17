"""Experiment runner (spec 3.7, step S5). Run: python experiments/run_experiments.py

Runs every method on every instance with seeds 0-29 and the frozen budget, then
writes three files to results/:

- final_metrics.csv   one row per run: the best schedule's metrics (spec 3.8),
                      the run time, and the mean fitness of every schedule scored.
- checkpoints.csv     one row per run per checkpoint: best-so-far fitness after
                      100, 200, ... evaluations (for the convergence plots).
- best_schedules.npz  the best schedule of each run, keyed "instance/method/seed"
                      (for the landscape analysis and the instance-level notes).

Resumable: each finished run is saved to its own file in results/runs/ first,
and a run whose file already exists is skipped. If the script is stopped, just
start it again. The combined files above are rebuilt from results/runs/ at the
end of every invocation.

Fairness (spec 3.7): every method gets the same instances, the same seed list,
the same budget and the same evaluate function. make_result asserts that each
run scored exactly `budget` schedules; this script checks it again and checks
that every method has the same number of runs per instance.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.instance import load_instance  # noqa: E402
from src.feasible_ga import run_ga_feasible  # noqa: E402
from src.ga import run_ga  # noqa: E402
from src.naive_fitness import run_ga_feasible_naive, run_ga_naive  # noqa: E402
from src.random_search import run_feasible_random_search, run_random_search  # noqa: E402
from src.run_result import BUDGET  # noqa: E402

INSTANCES = ["ordinary_week", "release_week"]
METHODS = {
    "ga": run_ga,
    "random": run_random_search,  # uniform random search, the promised baseline
    "feasible_random": run_feasible_random_search,  # stronger optional baseline
}
# Not part of the main comparison: the naive-fitness ablation (S7), run on its own
# with: python experiments/run_experiments.py --methods ga_naive --instances release_week \
#           --out results/ablation
# Its checkpoints hold NAIVE fitness; its final metrics use the real evaluate.
# Also kept apart: the GA with feasibility-preserving operators, run with:
# python experiments/run_experiments.py --methods ga_feasible --out results/feasible_ga
# and that GA's own ablation: --methods ga_feasible_naive --instances release_week \
#           --out results/feasible_ablation
EXTRA_METHODS = {
    "ga_naive": run_ga_naive,
    "ga_feasible": run_ga_feasible,
    "ga_feasible_naive": run_ga_feasible_naive,
}
ALL_METHODS = METHODS | EXTRA_METHODS
SEEDS = list(range(30))  # the same seed list for every method (spec 3.7)
METRICS = [
    "f", "C", "K", "O", "C_norm", "K_norm", "O_norm", "V_double", "V_avail", "P",
    "unfilled", "frac_meeting_skill", "peak_shortfall",
]  # fmt: skip


def run_file(out_dir, instance, method, seed):
    """Where one finished run is saved."""
    return out_dir / "runs" / instance / method / f"seed_{seed:02d}.json"


def save_run(path, record):
    """Write to a temporary file, then rename it.

    The rename is atomic, so a run file is either complete or absent: a run
    interrupted halfway leaves nothing behind and is simply redone on resume.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record))
    tmp.replace(path)


def do_run(inst, method, seed, budget):
    """Run one method once and return everything worth keeping, as plain JSON types."""
    start = time.time()
    result = ALL_METHODS[method](inst, budget, seed)
    seconds = time.time() - start
    assert result.n_evals == budget, "equal budget broken"

    return {
        "instance": inst.name,
        "method": method,
        "seed": seed,
        "budget": budget,
        "n_evals": result.n_evals,
        "seconds": seconds,
        "mean_f": result.mean_f,  # mean of ALL schedules scored, a reference value
        "metrics": {key: float(result.metrics[key]) for key in METRICS},
        "checkpoints": result.checkpoints.tolist(),
        "best_so_far": result.best_so_far.tolist(),
        "best_x": result.best_x.tolist(),
    }


def run_all(out_dir, instances, methods, seeds, budget, log=print):
    """Run every (instance, method, seed) that has no saved file yet."""
    for name in instances:
        inst = load_instance(ROOT / "data" / "instances" / f"{name}.npz")
        for method in methods:
            for seed in seeds:
                path = run_file(out_dir, name, method, seed)
                if path.exists():
                    saved = json.loads(path.read_text())
                    if saved["budget"] != budget:
                        raise ValueError(
                            f"{path} was run with budget {saved['budget']}, not {budget}. "
                            "Delete results/runs/ or use another --out folder."
                        )
                    continue  # already done: this is what makes the script resumable

                record = do_run(inst, method, seed, budget)
                save_run(path, record)
                log(
                    f"{name:14s} {method:16s} seed {seed:2d}  "
                    f"f {record['metrics']['f']:10.4f}  {record['seconds']:5.1f} s"
                )


def collect(out_dir, instances, methods, seeds):
    """Read the saved runs and return (final_metrics, checkpoints, best_schedules)."""
    rows, checkpoint_rows, schedules = [], [], {}
    for name in instances:
        for method in methods:
            for seed in seeds:
                path = run_file(out_dir, name, method, seed)
                if not path.exists():
                    continue
                run = json.loads(path.read_text())
                key = {"instance": name, "method": method, "seed": seed}
                rows.append(
                    key
                    | {k: run[k] for k in ["budget", "n_evals", "seconds", "mean_f"]}
                    | run["metrics"]
                )
                for evals, best in zip(run["checkpoints"], run["best_so_far"]):
                    checkpoint_rows.append(key | {"evals": evals, "best_so_far": best})
                schedules[f"{name}/{method}/{seed}"] = np.array(run["best_x"])

    return pd.DataFrame(rows), pd.DataFrame(checkpoint_rows), schedules


def check_counts(final, instances, methods, n_seeds):
    """Every method must have n_seeds runs on every instance, all with equal budgets."""
    counts = final.groupby(["instance", "method"]).size()
    for name in instances:
        for method in methods:
            have = counts.get((name, method), 0)
            assert have == n_seeds, (
                f"{name} / {method}: {have} runs, expected {n_seeds}"
            )
    assert final["n_evals"].nunique() == 1, "methods used different budgets"
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument(
        "--seeds", type=int, default=len(SEEDS), help="use seeds 0..n-1"
    )
    parser.add_argument("--instances", nargs="+", default=INSTANCES)
    parser.add_argument(
        "--methods", nargs="+", default=list(METHODS), choices=list(ALL_METHODS)
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    seeds = list(range(args.seeds))

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "run_log.txt"

    def log(line):
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    start = time.time()
    log(
        f"--- start {time.strftime('%Y-%m-%d %H:%M:%S')}  budget {args.budget}  seeds 0-{seeds[-1]}"
    )
    run_all(args.out, args.instances, args.methods, seeds, args.budget, log)

    final, checkpoints, schedules = collect(
        args.out, args.instances, args.methods, seeds
    )
    final.to_csv(args.out / "final_metrics.csv", index=False)
    checkpoints.to_csv(args.out / "checkpoints.csv", index=False)
    np.savez_compressed(args.out / "best_schedules.npz", **schedules)

    counts = check_counts(final, args.instances, args.methods, len(seeds))
    log(f"runs per instance and method:\n{counts.to_string()}")
    log(f"compute time of all saved runs: {final['seconds'].sum() / 60:.1f} min")
    log(f"--- done in {(time.time() - start) / 60:.1f} min (this invocation)")


if __name__ == "__main__":
    main()
