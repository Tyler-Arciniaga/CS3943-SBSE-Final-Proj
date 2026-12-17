"""Tables and figures for the final report. Run: python experiments/analyze_paper.py

The older analysis scripts cover the original GA (P-GA). This one puts the
feasibility-preserving GA (F-GA) and the two extra baselines next to it. It reads
saved runs only, so no search is repeated:

- results/                    P-GA, feasible random (FRS), uniform random (RS)
- results/feasible_ga/        F-GA
- results/feasible_ablation/  F-GA maximizing the naive fitness (release_week)

The greedy schedule and the proven optimum are recomputed (under a second).

Writes to results/paper/:
- stats.csv              Mann-Whitney U and A12 for every pair of the 4 random methods
- comparison.csv         mean metrics per method, gap to the optimum, runs beating greedy
- convergence.csv        when each GA becomes valid, overtakes FRS, reaches 95% / 99%
- small_budget.csv       F-GA against FRS if the runs had stopped early
- random_swaps.csv       what one random swap does to each GA's final schedules
- improving_moves.csv    how many of ALL single moves still improve F-GA's schedules
- cost_coverage.csv      Spearman rho between K and C over each method's runs
- shortfall.csv          slots left short per demand level, for both GAs and the optimum
- shortfall_place.csv    shortfall points per stream and per day, same three
- ablation.csv           F-GA with our fitness against F-GA with the naive fitness
- convergence_<instance>.png, final_fitness.png, shortfall.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from experiments.analyze import a12, convergence_curves, magnitude, overtake_per_seed  # noqa: E402
from experiments.analyze_instances import DAYS, STREAMS, evals_to_reach, shortfall_per_slot  # noqa: E402
from experiments.analyze_landscape import ablation_table, add_naive_f, cost_coverage_table  # noqa: E402
from src.exact import solve_exact  # noqa: E402
from src.fitness import evaluate, evaluate_batch  # noqa: E402
from src.greedy import run_greedy  # noqa: E402
from src.instance import load_instance  # noqa: E402
from src.landscape import TOLERANCE, swap_effects  # noqa: E402

INSTANCES = ["ordinary_week", "release_week"]
METHODS = ["ga_feasible", "ga", "feasible_random", "random"]  # the random methods
PAIRS = [(a, b) for i, a in enumerate(METHODS) for b in METHODS[i + 1 :]]  # 6 pairs
LABELS = {"ga_feasible": "F-GA", "ga": "P-GA", "feasible_random": "FRS", "random": "RS",
          "greedy": "Greedy", "exact": "Optimum"}  # fmt: skip
COLORS = {"ga_feasible": "#4a3aa7", "ga": "#2a78d6", "feasible_random": "#eb6834",
          "random": "#1baf7a", "greedy": "#0b0b0b", "exact": "#898781"}  # fmt: skip
METRICS = ["f", "C", "K", "O", "V_double", "V_avail", "unfilled",
           "frac_meeting_skill", "peak_shortfall"]  # fmt: skip
SMALL_BUDGETS = [1_000, 2_000, 3_000, 4_000, 6_000, 8_000, 10_000]


def load_runs(results):
    """Join the saved runs of both GAs and both random searches."""
    folders = [results, results / "feasible_ga"]
    final = pd.concat([pd.read_csv(d / "final_metrics.csv") for d in folders], ignore_index=True)
    checks = pd.concat([pd.read_csv(d / "checkpoints.csv") for d in folders], ignore_index=True)
    best = {}
    for d in folders:
        best |= dict(np.load(d / "best_schedules.npz"))
    return final, checks, best


def schedules_of(best, instance, method):
    """All final schedules of one method on one instance, one per row."""
    return np.array([x for key, x in best.items() if key.startswith(f"{instance}/{method}/")])


# ---------------------------------------------------------------- tables


def stats_table(final):
    """Mann-Whitney U and A12 per pair, Bonferroni-corrected for the pairs per instance."""
    rows = []
    for name in INSTANCES:
        for a, b in PAIRS:
            fa = final.query("instance == @name and method == @a")["f"]
            fb = final.query("instance == @name and method == @b")["f"]
            u, p = mannwhitneyu(fa, fb, alternative="two-sided")
            effect = a12(fa, fb)
            rows.append({"instance": name, "a": a, "b": b, "U": u, "p": p,
                         "p_bonferroni": min(1.0, p * len(PAIRS)), "A12": effect,
                         "effect": magnitude(effect)})  # fmt: skip
    return pd.DataFrame(rows)


def comparison(final, fixed):
    """One row per method. fixed[instance] holds the greedy and the exact schedule."""
    rows = []
    for name, schedules in fixed.items():
        inst = load_instance(ROOT / "data" / "instances" / f"{name}.npz")
        scores = {method: evaluate(x, inst) for method, x in schedules.items()}
        optimum, greedy = scores["exact"]["f"], scores["greedy"]["f"]
        for method in METHODS:
            runs = final.query("instance == @name and method == @method")
            rows.append({"instance": name, "method": method, "runs": len(runs)}
                        | runs[METRICS].mean().to_dict()
                        | {"f_std": runs["f"].std(), "f_min": runs["f"].min(),
                           "f_median": runs["f"].median(), "f_max": runs["f"].max(),
                           "mean_f_all": runs["mean_f"].mean(), "seconds": runs["seconds"].mean(),
                           "beats_greedy": (runs["f"] > greedy + 1e-9).sum()})  # fmt: skip
        for method, score in scores.items():
            rows.append({"instance": name, "method": method, "runs": 1}
                        | {k: score[k] for k in METRICS})  # fmt: skip
        for row in rows:
            if row["instance"] == name:
                row["gap_percent"] = 100 * (optimum - row["f"]) / optimum
    return pd.DataFrame(rows)


def convergence_table(checks, scores):
    """Per GA: evaluations until valid, ahead of FRS for good, at 95% / 99%, and past greedy."""
    rows = []
    for name in INSTANCES:
        for method in ["ga_feasible", "ga"]:
            runs = checks.query("instance == @name and method == @method")
            valid, p95, p99, last, greedy = [], [], [], [], []
            for _, curve in runs.groupby("seed"):
                end = curve["best_so_far"].iloc[-1]
                valid.append(evals_to_reach(curve, 0.0))
                p95.append(evals_to_reach(curve, 0.95 * end))
                p99.append(evals_to_reach(curve, 0.99 * end))
                last.append(evals_to_reach(curve, end - 1e-12))
                greedy.append(evals_to_reach(curve, scores[name]["greedy"] + 1e-9))
            ahead = overtake_per_seed(checks, name, leader=method)
            reached = [e for e in ahead if e is not None]
            rows.append({"instance": name, "method": method,
                         "valid_median": np.median(valid), "valid_max": max(valid),
                         "ahead_runs": len(reached), "ahead_min": min(reached),
                         "ahead_median": np.median(reached), "ahead_max": max(reached),
                         "p95_median": np.median(p95), "p99_median": np.median(p99),
                         "last_gain_median": np.median(last),
                         "greedy_passed_runs": np.isfinite(greedy).sum(),
                         "greedy_passed_median": np.median(greedy)})  # fmt: skip
    return pd.DataFrame(rows)


def small_budget_table(checks):
    """Every run's best-so-far read at a smaller budget, paired by seed with FRS."""
    wide = checks.pivot_table(index=["instance", "evals", "seed"], columns="method",
                              values="best_so_far")  # fmt: skip
    rows = []
    for name in INSTANCES:
        for budget in SMALL_BUDGETS:
            at = wide.loc[(name, budget)]
            rows.append({"instance": name, "budget": budget,
                         "fga_mean": at["ga_feasible"].mean(), "frs_mean": at["feasible_random"].mean(),
                         "fga_valid": (at["ga_feasible"] >= 0).sum(),
                         "fga_ahead": (at["ga_feasible"] > at["feasible_random"]).sum()})  # fmt: skip
    return pd.DataFrame(rows)


def improving_moves(X, inst):
    """For each schedule, try EVERY swap and EVERY reassign and count the improving ones.

    Zero improving moves means the schedule is a true local optimum: no single
    mutation of the GA could make it better.
    """
    n_slots, n_ids = X.shape[1], inst.n_employees + 1
    i, j = np.triu_indices(n_slots, k=1)  # every pair of different slots, once
    slot = np.repeat(np.arange(n_slots), n_ids)
    person = np.tile(np.arange(n_ids), n_slots)

    rows = []
    for x in X:
        f = evaluate(x, inst)["f"]
        swaps = np.tile(x, (len(i), 1))
        row = np.arange(len(i))
        swaps[row, i], swaps[row, j] = x[j], x[i]
        reassigns = np.tile(x, (len(slot), 1))
        reassigns[np.arange(len(slot)), slot] = person
        gain_swap = evaluate_batch(swaps, inst)["f"] - f
        gain_reassign = evaluate_batch(reassigns, inst)["f"] - f
        # Best single reassign of every slot, and which short slots it improves.
        gain_per_slot = gain_reassign.reshape(n_slots, n_ids).max(axis=1)
        short = shortfall_per_slot(x, inst) > 0
        fixable = short & (gain_per_slot > TOLERANCE)
        rows.append({"improving_swaps": (gain_swap > TOLERANCE).sum(),
                     "improving_reassigns": (gain_reassign > TOLERANCE).sum(),
                     "best_gain": max(gain_swap.max(), gain_reassign.max()),
                     "short_slots": short.sum(), "short_fixable": fixable.sum(),
                     "gain_if_fixed": gain_per_slot[fixable].sum()})  # fmt: skip
    return pd.DataFrame(rows)


def shortfall_tables(best, fixed):
    """Slots left short by demand level, and shortfall points by stream and by day."""
    by_demand, by_place = [], []
    for name in INSTANCES:
        inst = load_instance(ROOT / "data" / "instances" / f"{name}.npz")
        groups = {m: schedules_of(best, name, m) for m in ["ga", "ga_feasible"]}
        groups["exact"] = fixed[name]["exact"][None, :]
        for method, X in groups.items():
            short = np.array([shortfall_per_slot(x, inst) for x in X])  # (runs, slots)
            for d in np.unique(inst.d):
                part = short[:, inst.d == d]
                by_demand.append({"instance": name, "method": method, "d": int(d),
                                  "slots": part.shape[1], "short_per_run": (part > 0).sum(axis=1).mean(),
                                  "share_short": (part > 0).mean()})  # fmt: skip
            places = {s: inst.stream == k for k, s in enumerate(STREAMS)}
            places |= {day: inst.day == k for k, day in enumerate(DAYS)}
            by_place.append({"instance": name, "method": method, "points": short.sum(axis=1).mean()}
                            | {p: short[:, mask].sum(axis=1).mean() for p, mask in places.items()})  # fmt: skip
    return pd.DataFrame(by_demand), pd.DataFrame(by_place)


def ablation(results, final, best):
    """F-GA with our fitness against F-GA with the naive one, on the real metrics."""
    folder = results / "feasible_ablation"
    naive = pd.read_csv(folder / "final_metrics.csv")
    names = list(naive["instance"].unique())
    ours = final[(final["method"] == "ga_feasible") & final["instance"].isin(names)]
    both = pd.concat([ours, naive], ignore_index=True)
    both = add_naive_f(both, best | dict(np.load(folder / "best_schedules.npz")), names)
    # ablation_table expects the names of the original ablation.
    both["method"] = both["method"].replace({"ga_feasible": "ga", "ga_feasible_naive": "ga_naive"})
    return ablation_table(both)


# ---------------------------------------------------------------- figures


def tidy(ax):
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def plot_convergence(curves, instance, scores, path):
    """Left: all four methods. Right: zoom on valid schedules, with greedy and the optimum."""
    data = curves[curves["instance"] == instance]
    fig, (full, zoom) = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax in (full, zoom):
        for method in METHODS:
            rows = data[data["method"] == method]
            ax.fill_between(rows["evals"], rows["mean"] - rows["std"], rows["mean"] + rows["std"],
                            color=COLORS[method], alpha=0.18, lw=0)  # fmt: skip
            ax.plot(rows["evals"], rows["mean"], color=COLORS[method], lw=2, label=LABELS[method])
        ax.set_xlabel("Evaluations")
        tidy(ax)
    zoom.axhline(scores["exact"], color=COLORS["exact"], lw=1.2, ls="--", label="Optimum")
    zoom.axhline(scores["greedy"], color=COLORS["greedy"], lw=1.2, ls=":", label="Greedy")
    zoom.set_xscale("log")
    zoom.set_xlim(left=1_000)
    zoom.set_ylim(0.24, 0.365)
    full.set_ylabel("Best fitness so far (mean, band = ±1 std)")
    full.set_title("Full range")
    zoom.set_title("Zoom on valid schedules (log x-axis)")
    full.legend(frameon=False, loc="center right")
    handles, labels = zoom.get_legend_handles_labels()
    keep = [k for k, label in enumerate(labels) if label != LABELS["random"]]  # RS is off the scale
    zoom.legend([handles[k] for k in keep], [labels[k] for k in keep], frameon=False, loc=(0.74, 0.29))
    fig.suptitle(f"Convergence on {instance}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_final_fitness(final, scores, path):
    """Every run of both GAs, with greedy and the optimum as lines."""
    fig, axes = plt.subplots(1, len(INSTANCES), figsize=(9, 4))
    rng = np.random.default_rng(0)  # horizontal jitter only
    for ax, name in zip(axes, INSTANCES):
        for position, method in enumerate(["ga_feasible", "ga"]):
            f = final.query("instance == @name and method == @method")["f"]
            ax.scatter(position + rng.uniform(-0.12, 0.12, len(f)), f, s=24, alpha=0.8,
                       color=COLORS[method])  # fmt: skip
            ax.hlines(f.median(), position - 0.25, position + 0.25, color="0.2", lw=2)
        for method, style in [("exact", "--"), ("greedy", ":")]:
            ax.axhline(scores[name][method], color=COLORS[method], ls=style, lw=1.4)
            ax.annotate(LABELS[method], (1.42, scores[name][method]), xytext=(0, 3),
                        textcoords="offset points", ha="right", fontsize=9)  # fmt: skip
        ax.set_xticks([0, 1], ["F-GA", "P-GA"])
        ax.set_xlim(-0.5, 1.45)
        ax.set_title(name)
        tidy(ax)
    axes[0].set_ylabel("Final best fitness per run (bar = median)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_shortfall(by_demand, path):
    """Share of slots left short per demand level: P-GA, F-GA and the optimum."""
    order = ["ga", "ga_feasible", "exact"]
    fig, axes = plt.subplots(1, len(INSTANCES), figsize=(9, 3.8), sharey=True)
    for ax, name in zip(axes, INSTANCES):
        rows = by_demand[by_demand["instance"] == name]
        for k, method in enumerate(order):
            part = rows[rows["method"] == method]
            bars = ax.bar(part["d"] + (k - 1) * 0.27, 100 * part["share_short"], 0.25,
                          color=COLORS[method], label=LABELS[method])  # fmt: skip
            ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
        levels = sorted(rows["d"].unique())
        ax.set_xticks(levels, [f"d = {d}" for d in levels])
        ax.set_title(name)
        ax.set_ylim(0, 8.6)  # room for the labels
        tidy(ax)
    axes[0].set_ylabel("Slots below required skill (%)")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=None, help="default: <results>/paper")
    args = parser.parse_args(argv)
    out = args.out or args.results / "paper"
    out.mkdir(parents=True, exist_ok=True)

    final, checks, best = load_runs(args.results)
    insts = {n: load_instance(ROOT / "data" / "instances" / f"{n}.npz") for n in INSTANCES}
    fixed = {n: {"greedy": run_greedy(i), "exact": solve_exact(i)} for n, i in insts.items()}
    scores = {n: {m: evaluate(x, insts[n])["f"] for m, x in fixed[n].items()} for n in INSTANCES}

    swaps, moves = [], []
    for name, inst in insts.items():
        for method in ["ga_feasible", "ga"]:
            X = schedules_of(best, name, method)
            effects = swap_effects(X, inst, 10_000, np.random.default_rng(0))
            swaps.append({"instance": name, "method": method} | effects)
            moves.append(improving_moves(X, inst).assign(instance=name, method=method))
    by_demand, by_place = shortfall_tables(best, fixed)

    tables = {
        "stats": stats_table(final),
        "comparison": comparison(final, fixed),
        "convergence": convergence_table(checks, scores),
        "small_budget": small_budget_table(checks),
        "random_swaps": pd.DataFrame(swaps),
        "improving_moves": pd.concat(moves, ignore_index=True),
        "cost_coverage": cost_coverage_table(final),
        "shortfall": by_demand,
        "shortfall_place": by_place,
        "ablation": ablation(args.results, final, best),
    }
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        for name, table in tables.items():
            table.to_csv(out / f"{name}.csv", index=False)
            shown = (table.groupby(["instance", "method"]).mean() if name == "improving_moves"
                     else table)  # fmt: skip
            print(f"\n{name}\n{shown}")

    curves = convergence_curves(checks)
    for name in INSTANCES:
        plot_convergence(curves, name, scores[name], out / f"convergence_{name}.png")
    plot_final_fitness(final, scores, out / "final_fitness.png")
    plot_shortfall(by_demand, out / "shortfall.png")
    print(f"\nwrote tables and figures to {out}")


if __name__ == "__main__":
    main()
