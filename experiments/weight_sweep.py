"""Weight sweep. Run: python experiments/weight_sweep.py

How much do the results depend on the weights 0.6 (coverage) / 0.3 (cost) / 0.1
(overtime)? Overtime stays at 0.1 and the other 0.9 is split between coverage and
cost in 7 ways. For every split and instance it runs:

- exact        the best possible schedule for that split (src/exact.py)
- greedy       hardest slots first (src/greedy.py)
- ga_feasible  the GA in src/feasible_ga.py, frozen settings, seeds 0-9

This tests how sensitive the results are. It does not tune the weights: they stay
at 0.6 / 0.3 / 0.1 and every split is reported.

Writes to results/:
- weight_sweep.csv          one row per run
- weight_sweep_summary.csv  one row per instance, split and method (GA: means)
- weight_sweep.png          coverage against wages, and the gap to the optimum
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.exact import solve_exact  # noqa: E402
from src.feasible_ga import run_ga_feasible  # noqa: E402
from src.fitness import W_COVERAGE, W_OVERTIME, WEIGHTS, evaluate, evaluate_batch  # noqa: E402
from src.greedy import run_greedy  # noqa: E402
from src.instance import load_instance  # noqa: E402
from src.run_result import BUDGET  # noqa: E402

INSTANCES = ["ordinary_week", "release_week"]
SPLITS = [(0.2, 0.7, W_OVERTIME), (0.3, 0.6, W_OVERTIME), (0.4, 0.5, W_OVERTIME),
          (0.5, 0.4, W_OVERTIME), WEIGHTS, (0.7, 0.2, W_OVERTIME), (0.8, 0.1, W_OVERTIME)]  # fmt: skip
SEEDS = list(range(10))
METRICS = ["f", "C", "K", "O", "V_double", "V_avail", "unfilled",
           "frac_meeting_skill", "peak_shortfall"]  # fmt: skip
LABELS = {"exact": "Optimum (integer programming)", "greedy": "Greedy",
          "ga_feasible": "F-GA"}  # fmt: skip
# Same colors as the report figures (experiments/analyze_paper.py).
COLORS = {"exact": "#898781", "greedy": "#0b0b0b", "ga_feasible": "#4a3aa7"}


def one_run(job):
    """Run one method once with one set of weights and return a row of results."""
    name, weights, method, seed, budget = job
    inst = load_instance(ROOT / "data" / "instances" / f"{name}.npz")

    def weighted_fitness(X, inst):  # what the GA maximizes
        return evaluate_batch(X, inst, weights)

    start = time.time()
    if method == "exact":
        x = solve_exact(inst, weights)
    elif method == "greedy":
        x = run_greedy(inst, weights=weights)
    else:
        x = run_ga_feasible(inst, budget, seed, fitness=weighted_fitness).best_x
    seconds = time.time() - start

    m = evaluate(x, inst, weights)
    return {"instance": name, "w_coverage": weights[0], "w_cost": weights[1],
            "method": method, "seed": seed, "seconds": seconds} | {k: m[k] for k in METRICS}  # fmt: skip


def add_gap(runs):
    """gap = optimal f - measured f, for the same instance and the same weights."""
    key = ["instance", "w_coverage"]
    optimum = runs[runs["method"] == "exact"].set_index(key)["f"].rename("f_optimum")
    runs = runs.join(optimum, on=key)
    runs["gap"] = runs["f_optimum"] - runs["f"]
    assert runs["gap"].min() > -1e-9, "a schedule beat the proven optimum"
    return runs.drop(columns="f_optimum")


def summarize(runs):
    """Mean per instance, split and method, plus how many GA runs beat greedy."""
    key = ["instance", "w_coverage", "w_cost", "method"]
    table = runs.groupby(key)[METRICS + ["gap", "seconds"]].mean()
    table.insert(0, "runs", runs.groupby(key).size())
    table["gap_max"] = runs.groupby(key)["gap"].max()  # the worst run

    greedy = runs[runs["method"] == "greedy"].set_index(["instance", "w_coverage"])["f"]
    ga = runs[runs["method"] == "ga_feasible"].join(greedy.rename("f_greedy"),
                                                    on=["instance", "w_coverage"])  # fmt: skip
    ga["beats_greedy"] = ga["f"] > ga["f_greedy"] + 1e-9
    table["beats_greedy"] = ga.groupby(key)["beats_greedy"].sum()
    table["beats_greedy"] = table["beats_greedy"].astype(
        "Int64"
    )  # blank for non-GA rows
    return table.reset_index()


def plot(table, path):
    """Top: coverage against wages. Bottom: gap to the optimum. One column per instance."""
    fig, axes = plt.subplots(2, len(INSTANCES), figsize=(12, 8.5), sharey="row")
    for column, name in enumerate(INSTANCES):
        trade_off, gap = axes[0][column], axes[1][column]
        rows = table[table["instance"] == name]
        for method, marker, size in [
            ("exact", "o", 5),
            ("greedy", "s", 8),
            ("ga_feasible", "o", 8),
        ]:
            m = rows[rows["method"] == method].sort_values("w_coverage")
            style = {"color": COLORS[method], "marker": marker, "markersize": size,
                     "markeredgecolor": "white", "label": LABELS[method]}  # fmt: skip
            trade_off.plot(
                m["K"], m["C"], linewidth=2 if method == "exact" else 0, **style
            )
            if method != "exact":  # the optimum's gap is 0 by definition
                gap.plot(m["w_coverage"], m["gap"], linewidth=2, **style)

        for _, best in rows[rows["method"] == "exact"].iterrows():
            ours = best["w_coverage"] == W_COVERAGE
            above = (
                best["w_coverage"] == 0.7
            )  # its point is too close to ours for both labels below
            trade_off.annotate(
                f"{best['w_coverage']:.1f} / {best['w_cost']:.1f}" + (" (ours)" if ours else ""),
                (best["K"], best["C"]), xytext=(0, 14) if above else (8, -18),
                textcoords="offset points", ha="center" if above else "left",
                fontsize=9, fontweight="bold" if ours else "normal", color="#0b0b0b")  # fmt: skip
        trade_off.set_title(name)
        trade_off.set_xlabel("Wage cost K ($, lower is better)")
        trade_off.margins(x=0.12, y=0.12)
        gap.axvline(W_COVERAGE, color="#898781", linewidth=1, linestyle=":")
        gap.set_xlabel("Coverage weight (cost weight = 0.9 - coverage weight)")
        gap.set_ylim(bottom=0)
    axes[0][0].set_ylabel("Coverage C (higher is better)")
    axes[1][0].set_ylabel("Gap to the optimum in f (lower is better)")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].legend(frameon=False, loc="lower right")
    axes[1][0].legend(frameon=False, loc="best")
    fig.suptitle(
        "Weight sweep: labels are coverage weight / cost weight, F-GA points are means"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--seeds", type=int, default=len(SEEDS), help="GA seeds 0..n-1")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--plot-only", action="store_true",
                        help="redo the summary and figure from weight_sweep.csv")  # fmt: skip
    args = parser.parse_args(argv)

    if args.plot_only:
        runs = pd.read_csv(args.out / "weight_sweep.csv")
    else:
        jobs = []
        for name in INSTANCES:
            for weights in SPLITS:
                jobs += [(name, weights, "exact", None, args.budget),
                         (name, weights, "greedy", None, args.budget)]  # fmt: skip
                jobs += [
                    (name, weights, "ga_feasible", s, args.budget)
                    for s in SEEDS[: args.seeds]
                ]
        # Runs are independent and seeded, so running them in parallel changes
        # nothing except the time per run, which is longer than when run alone.
        with ProcessPoolExecutor() as pool:
            runs = add_gap(pd.DataFrame(pool.map(one_run, jobs)))
        runs.to_csv(args.out / "weight_sweep.csv", index=False)

    table = summarize(runs)
    table.to_csv(args.out / "weight_sweep_summary.csv", index=False)
    plot(table, args.out / "weight_sweep.png")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(
            table.drop(columns=["V_double", "V_avail", "seconds"])
            .round(5)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
