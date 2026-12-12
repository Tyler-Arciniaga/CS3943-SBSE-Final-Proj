"""Landscape analysis and naive-fitness ablation (step S7, spec 3.9).

Run after both of these:
    python experiments/run_experiments.py                                   # main runs
    python experiments/run_experiments.py --methods ga_naive --instances release_week \
        --out results/ablation
Then:
    python experiments/analyze_landscape.py

Writes to results/:
- landscape_plateau.csv      what one random swap does, from 4 kinds of schedules
- cost_coverage.csv          Spearman correlation of cost K and coverage C over the
                             30 final schedules, per instance and method
- cost_vs_coverage.png       scatter of K against C, one dot per final schedule
- ablation_table.csv         GA with our fitness vs GA with the naive fitness,
                             both judged on the real metrics (spec 3.8).
                             release_week only: the naive fitness ignores demand d,
                             and d is the only difference between the instances, so
                             the naive GA gives identical results on both.
- ablation.png               the main ablation metrics, one dot per run
- landscape_summary.md       the tables in markdown. Numbers only: the interpretation
                             is in reports/landscape_interpretation.md.

Spearman correlation (rho): +1 = the higher K, the higher C (always), 0 = no
relation, -1 = opposite. It only uses ranks, like Mann-Whitney.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu, spearmanr  # noqa: E402

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from experiments.analyze import COLORS, LABELS, METHODS, a12, magnitude, markdown_table  # noqa: E402
from src.instance import load_instance  # noqa: E402
from src.landscape import swap_effects  # noqa: E402
from src.naive_fitness import evaluate_naive_batch  # noqa: E402
from src.random_search import draw_feasible, draw_uniform  # noqa: E402

N_SWAPS = 10_000  # random swaps sampled per kind of start schedule (spec 3.9)
N_STARTS = 30  # start schedules per kind (30 = one per experiment run)
SEED = 0  # for drawing random start schedules and the swaps
INSTANCES = ["ordinary_week", "release_week"]

NAIVE_COLOR = "#6a4ce2"  # violet: the naive GA is a different method from all three
ABLATION_LABELS = {"ga": "GA, our fitness", "ga_naive": "GA, naive fitness"}
# Metrics compared in the ablation. True = higher is better.
ABLATION_METRICS = {
    "f": True,
    "naive_f": True,
    "C": True,
    "K": False,
    "frac_meeting_skill": True,
    "peak_shortfall": False,
    "unfilled": False,
}


def best_schedules(schedules, instance, method, seeds):
    """The 30 final best schedules of one method, as a (30, N) array."""
    return np.array([schedules[f"{instance}/{method}/{seed}"] for seed in seeds])


# ---------------------------------------------------------------- plateaus


def plateau_table(instances, schedules, seeds, n_swaps=N_SWAPS):
    """What one random swap does, starting from four kinds of schedule.

    - uniform random draws: what the GA's first generation looks like
    - feasible random draws: valid but unoptimized
    - feasible random final bests: best of 100,000 valid draws
    - GA final bests: where the GA ends up
    """
    rows = []
    for name in instances:
        inst = load_instance(ROOT / "data" / "instances" / f"{name}.npz")
        rng = np.random.default_rng(SEED)
        starts = {
            "uniform random draws": draw_uniform(inst, N_STARTS, rng),
            "feasible random draws": draw_feasible(inst, N_STARTS, rng),
            "feasible random final bests": best_schedules(schedules, name, "feasible_random", seeds),
            "GA final bests": best_schedules(schedules, name, "ga", seeds),
        }
        for kind, X in starts.items():
            effects = swap_effects(X, inst, n_swaps, np.random.default_rng(SEED))
            rows.append({"instance": name, "start": kind} | effects)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- cost vs coverage


def cost_coverage_table(final):
    """Spearman rho between K and C over the final schedules of each method."""
    rows = []
    for (instance, method), group in final.groupby(["instance", "method"]):
        rho, p = spearmanr(group["K"], group["C"])
        rows.append({"instance": instance, "method": method, "runs": len(group),
                     "rho": rho, "p": p, "K_mean": group["K"].mean(), "C_mean": group["C"].mean()})
    return pd.DataFrame(rows)


def plot_cost_vs_coverage(final, table, path):
    instances = sorted(final["instance"].unique())
    fig, axes = plt.subplots(1, len(instances), figsize=(6 * len(instances), 4.5), squeeze=False)
    for ax, instance in zip(axes[0], instances):
        for method in METHODS:
            rows = final[(final["instance"] == instance) & (final["method"] == method)]
            if rows.empty:
                continue
            rho = table.query("instance == @instance and method == @method")["rho"].iloc[0]
            ax.scatter(rows["K"], rows["C"], s=24, alpha=0.8, color=COLORS[method],
                       label=f"{LABELS[method]} (rho = {rho:.2f})")
        ax.set_title(instance)
        ax.set_xlabel("Wage cost K ($, lower is better)")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper right")
    axes[0][0].set_ylabel("Coverage C (higher is better)")
    fig.suptitle("Final schedules: cost against coverage (one dot per run)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- ablation


def add_naive_f(final, schedules, instances):
    """Add the column naive_f: the naive fitness of each run's final best schedule."""
    assert final.index.is_unique, "rows must have unique labels, or .loc writes to several"
    final = final.copy()
    final["naive_f"] = np.nan
    for name in instances:
        inst = load_instance(ROOT / "data" / "instances" / f"{name}.npz")
        for index, row in final[final["instance"] == name].iterrows():
            x = schedules[f"{name}/{row['method']}/{row['seed']}"]
            final.loc[index, "naive_f"] = evaluate_naive_batch(x[None, :], inst)["f"][0]
    return final


def ablation_table(final):
    """Per instance and metric: GA vs naive GA means, Mann-Whitney p and A12.

    A12 here is the chance that a GA run is BETTER than a naive-GA run on that
    metric (for "lower is better" metrics like K, lower counts as better).
    """
    rows = []
    for instance, group in final.groupby("instance"):
        for metric, higher_better in ABLATION_METRICS.items():
            ours = group.loc[group["method"] == "ga", metric].to_numpy()
            naive = group.loc[group["method"] == "ga_naive", metric].to_numpy()
            if np.ptp(np.concatenate([ours, naive])) == 0:
                p = 1.0  # every value identical: nothing to test
            else:
                p = mannwhitneyu(ours, naive, alternative="two-sided").pvalue
            # Flip the sign for lower-is-better metrics so A12 always means "GA is better".
            sign = 1 if higher_better else -1
            effect = a12(sign * ours, sign * naive)
            rows.append({
                "instance": instance, "metric": metric,
                "better": "higher" if higher_better else "lower",
                "ga_mean": ours.mean(), "ga_naive_mean": naive.mean(),
                "p": p, "significant": p < 0.05,
                "A12_ga_better": effect, "effect": magnitude(effect),
            })  # fmt: skip
    return pd.DataFrame(rows)


def plot_ablation(final, path):
    """One dot per run: GA with our fitness against GA with the naive fitness."""
    panels = [
        ("f", "Our fitness f"),
        ("naive_f", "Naive fitness"),
        ("K", "Wage cost K ($)"),
        ("frac_meeting_skill", "Slots meeting required skill"),
    ]
    instances = sorted(final["instance"].unique())
    fig, axes = plt.subplots(len(instances), len(panels),
                             figsize=(3.6 * len(panels), 3.4 * len(instances)), squeeze=False)
    colors = {"ga": COLORS["ga"], "ga_naive": NAIVE_COLOR}
    rng = np.random.default_rng(0)  # horizontal jitter only
    for r, instance in enumerate(instances):
        for c, (metric, title) in enumerate(panels):
            ax = axes[r][c]
            for position, method in enumerate(["ga", "ga_naive"]):
                values = final.loc[(final["instance"] == instance) & (final["method"] == method),
                                   metric]
                jitter = rng.uniform(-0.12, 0.12, len(values))
                ax.scatter(position + jitter, values, s=18, alpha=0.8, color=colors[method])
                ax.hlines(values.median(), position - 0.25, position + 0.25, color="0.2", lw=2)
            ax.set_xticks([0, 1], ["Our\nfitness", "Naive\nfitness"])
            ax.set_xlim(-0.6, 1.6)
            ax.set_title(title if r == 0 else "")
            ax.grid(axis="y", alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
        axes[r][0].set_ylabel(instance)
    fig.suptitle("Ablation: which fitness the GA maximized (line = median of 30 runs)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- summary


def write_summary(path, plateaus, cost_cov, ablation):
    pct = "{:.1%}"
    lines = [
        "# S7 landscape and ablation summary",
        "",
        "Generated by `experiments/analyze_landscape.py`. Rerun it instead of editing.",
        "Numbers only. The interpretation, written for the default configuration, is in",
        "`reports/landscape_interpretation.md`.",
        "",
        "## Plateaus: what one random swap does (`landscape_plateau.csv`)",
        "",
        f"{N_SWAPS:,} random swaps per row, spread over {N_STARTS} start schedules.",
        "`equal` is the plateau measure (fitness unchanged, tolerance 1e-12); it includes",
        "`no_op`, swaps of two slots holding the same ID, which change nothing at all.",
        "`new_violation`: the swap created a double-booking or a day-off assignment.",
        "",
        markdown_table(plateaus.drop(columns="n_swaps"), {
            "no_op": pct, "equal": pct, "better": pct, "worse": pct,
            "new_violation": pct, "mean_change_when_worse": "{:.3f}",
        }),  # fmt: skip
        "",
        "## Cost against coverage (`cost_coverage.csv`, `cost_vs_coverage.png`)",
        "",
        "Spearman rho between wage cost K and coverage C over each method's 30 final schedules.",
        "Positive rho: runs that reached more coverage also paid more, i.e. the two conflict.",
        "",
        markdown_table(cost_cov, {"rho": "{:.3f}", "p": "{:.1e}", "K_mean": "{:,.0f}",
                                  "C_mean": "{:.1f}"}),
        "",
        "## Naive-fitness ablation (`ablation_table.csv`, `ablation.png`)",
        "",
        "Same GA, same budget and seeds; only the fitness it maximizes differs. All metrics",
        "except `naive_f` are the real ones (spec 3.8). A12_ga_better = chance that a run",
        "with our fitness beats a run with the naive fitness on that metric.",
        "",
        "`better` = which direction counts as an improvement for that metric: `higher` (f,",
        "naive_f, C, frac_meeting_skill) or `lower` (K, peak_shortfall, unfilled). A12_ga_better",
        "follows it, so in every row A12 > 0.5 means our fitness did better, < 0.5 means the",
        "naive fitness did better, and 0.5 means no difference.",
        "",
        markdown_table(ablation, {
            "ga_mean": "{:.4g}", "ga_naive_mean": "{:.4g}", "p": "{:.1e}", "A12_ga_better": "{:.3f}",
        }),  # fmt: skip
        "",
    ]
    path.write_text("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--ablation", type=Path, default=None,
                        help="folder of the ga_naive runs (default: <results>/ablation)")
    parser.add_argument("--swaps", type=int, default=N_SWAPS)
    args = parser.parse_args(argv)
    out = args.results
    ablation_dir = args.ablation or out / "ablation"

    final = pd.read_csv(out / "final_metrics.csv")
    final = final[final["method"].isin(METHODS)]
    schedules = dict(np.load(out / "best_schedules.npz"))
    instances = [name for name in INSTANCES if name in set(final["instance"])]
    seeds = sorted(final["seed"].unique())

    plateaus = plateau_table(instances, schedules, seeds, args.swaps)
    plateaus.to_csv(out / "landscape_plateau.csv", index=False)

    cost_cov = cost_coverage_table(final)
    cost_cov.to_csv(out / "cost_coverage.csv", index=False)
    plot_cost_vs_coverage(final, cost_cov, out / "cost_vs_coverage.png")

    naive = pd.read_csv(ablation_dir / "final_metrics.csv")
    schedules |= dict(np.load(ablation_dir / "best_schedules.npz"))
    ablation_instances = [name for name in instances if name in set(naive["instance"])]
    ours = final[(final["method"] == "ga") & final["instance"].isin(ablation_instances)]
    # ignore_index: give every row its own label (both files start counting at 0)
    both = pd.concat([ours, naive], ignore_index=True)
    both = add_naive_f(both, schedules, ablation_instances)
    ablation = ablation_table(both)
    ablation.to_csv(out / "ablation_table.csv", index=False)
    plot_ablation(both, out / "ablation.png")

    write_summary(out / "landscape_summary.md", plateaus, cost_cov, ablation)
    print(f"wrote landscape and ablation results to {out}")


if __name__ == "__main__":
    main()
