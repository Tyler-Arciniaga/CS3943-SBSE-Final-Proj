"""Statistics and figures (step S6). Run: python experiments/analyze.py

Reads the output of run_experiments.py (results/final_metrics.csv and
results/checkpoints.csv) and writes to results/:

- stats.csv                     Mann-Whitney U tests on the 30 final best fitness
                                values, one row per instance per pair of methods.
- comparison_table.csv          per instance and method: final fitness spread and
                                the mean of every metric from spec 3.8.
- convergence_<instance>.png    mean best-so-far fitness with a +/- 1 std band,
                                all three methods on the same axes.
- final_fitness.png             every run's final best fitness, GA and the
                                feasibility-aware baseline.
- overtake.csv                  per instance: when the GA gets ahead of the feasible
                                baseline for good (mean curves, and run by run).
- analysis_summary.md           the tables above in markdown. Numbers only: the
                                interpretation is in reports/comparison_interpretation.md.

Three methods are compared (see DECISIONS.md, S5):
- ga               the genetic algorithm
- random           uniform random search (the baseline promised in the abstract)
- feasible_random  random search that only draws valid schedules (stronger baseline)

Statistics used:
- Mann-Whitney U (two-sided, alpha = 0.05): a rank test, so it does not assume the
  fitness values are normally distributed. It asks whether one method tends to
  give higher values than the other.
- Bonferroni correction: we run 3 tests per instance, so each p-value is multiplied
  by 3 (capped at 1). This keeps the chance of any false "significant" at 5%.
- Vargha-Delaney A12 effect size: the probability that a random run of method A
  beats a random run of method B (ties count half). 0.5 = no difference,
  1.0 = A always wins. The p-value says "is there a difference", A12 says "how big".
  It is the standard effect size in SBSE (Arcuri and Briand, 2011).
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window (works on any machine)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

ALPHA = 0.05
METHODS = ["ga", "feasible_random", "random"]
LABELS = {
    "ga": "GA",
    "feasible_random": "Feasible random search",
    "random": "Uniform random search",
}
# Fixed color per method, used in every figure (first three slots of the
# colorblind-checked reference palette).
COLORS = {"ga": "#257de0", "feasible_random": "#f47230", "random": "#00b894"}
# Pairs tested per instance: (A, B). A12 is the chance that A beats B.
PAIRS = [("ga", "random"), ("ga", "feasible_random"), ("feasible_random", "random")]
# Metrics from spec 3.8 shown in the comparison table (means over the 30 runs).
TABLE_METRICS = [
    "C", "K", "O", "V_double", "V_avail", "unfilled", "frac_meeting_skill", "peak_shortfall",
]  # fmt: skip


# ---------------------------------------------------------------- statistics


def a12(a, b):
    """Vargha-Delaney A12: probability that a value from `a` beats one from `b`.

    Compares every value of a with every value of b: a win counts 1, a tie 0.5.
    """
    a = np.asarray(a, dtype=float)[:, None]  # column, so a - b compares all pairs
    b = np.asarray(b, dtype=float)[None, :]
    wins = (a > b).sum() + 0.5 * (a == b).sum()
    return wins / (a.size * b.size)


def magnitude(effect):
    """Usual labels for A12 (Vargha and Delaney, 2000), based on the distance from 0.5."""
    distance = abs(effect - 0.5)
    if distance >= 0.21:  # A12 >= 0.71 or <= 0.29
        return "large"
    if distance >= 0.14:
        return "medium"
    if distance >= 0.06:
        return "small"
    return "negligible"


def statistical_tests(final):
    """Mann-Whitney U test and A12 for every pair of methods on every instance."""
    rows = []
    for instance, group in final.groupby("instance"):
        for method_a, method_b in PAIRS:
            fa = group.loc[group["method"] == method_a, "f"].to_numpy()
            fb = group.loc[group["method"] == method_b, "f"].to_numpy()
            if len(fa) == 0 or len(fb) == 0:
                continue  # a method was not run on this instance
            u, p = mannwhitneyu(fa, fb, alternative="two-sided")
            p_adj = min(1.0, p * len(PAIRS))
            effect = a12(fa, fb)
            rows.append({
                "instance": instance,
                "method_a": method_a,
                "method_b": method_b,
                "n_a": len(fa),
                "n_b": len(fb),
                "median_a": np.median(fa),
                "median_b": np.median(fb),
                "U": u,
                "p": p,
                "p_bonferroni": p_adj,
                "significant": p_adj < ALPHA,
                "A12": effect,
                "effect": magnitude(effect),
            })  # fmt: skip
    return pd.DataFrame(rows)


def comparison_table(final):
    """One row per instance and method: final fitness spread and mean metrics.

    `mean_f_all` is the mean fitness of EVERY schedule a method scored (not only
    the best), the reference value asked for in spec 3.7.
    """
    rows = []
    for (instance, method), group in final.groupby(["instance", "method"]):
        row = {
            "instance": instance,
            "method": method,
            "runs": len(group),
            "f_mean": group["f"].mean(),
            "f_std": group["f"].std(),
            "f_median": group["f"].median(),
            "f_min": group["f"].min(),
            "f_max": group["f"].max(),
            "mean_f_all": group["mean_f"].mean(),
        }
        row.update({metric: group[metric].mean() for metric in TABLE_METRICS})
        row["seconds"] = group["seconds"].mean()
        rows.append(row)

    table = pd.DataFrame(rows)
    table["order"] = table["method"].map({m: i for i, m in enumerate(METHODS)})
    table = table.sort_values(["instance", "order"]).drop(columns="order")  # GA first
    return table.reset_index(drop=True)


# ---------------------------------------------------------------- convergence


def convergence_curves(checkpoints):
    """Mean and std of best-so-far fitness over the 30 seeds at every checkpoint."""
    grouped = checkpoints.groupby(["instance", "method", "evals"])["best_so_far"]
    return grouped.agg(["mean", "std"]).reset_index()


def first_lasting_lead(lead, rival):
    """First checkpoint after which `lead` stays above `rival` for good.

    Both are Series indexed by evaluations. Returns None if `lead` is not ahead
    at the last checkpoint.
    """
    lead, rival = lead.align(rival, join="inner")
    ahead = (lead > rival).to_numpy()
    if len(ahead) == 0 or not ahead[-1]:
        return None
    behind = np.flatnonzero(~ahead)
    first = 0 if len(behind) == 0 else behind[-1] + 1  # right after the last time behind
    return int(lead.index[first])


def overtake_point(curves, instance, leader="ga", rival="feasible_random"):
    """Checkpoint after which `leader`'s MEAN curve stays above `rival`'s."""
    def curve(method):
        rows = curves[(curves["instance"] == instance) & (curves["method"] == method)]
        return rows.set_index("evals")["mean"]

    return first_lasting_lead(curve(leader), curve(rival))


def overtake_per_seed(checkpoints, instance, leader="ga", rival="feasible_random"):
    """Same as overtake_point, but run by run: leader seed s against rival seed s.

    The mean curve's crossing is set by the slowest run (the mean stays low until
    every GA run has a valid schedule), so the per-run spread is the fairer number.
    Returns a list with one entry per seed (None where the leader never got ahead).
    """
    data = checkpoints[checkpoints["instance"] == instance]
    result = []
    for seed in sorted(data["seed"].unique()):
        def curve(method):
            rows = data[(data["method"] == method) & (data["seed"] == seed)]
            return rows.set_index("evals")["best_so_far"]

        result.append(first_lasting_lead(curve(leader), curve(rival)))
    return result


def plot_convergence(curves, instance, path):
    """Two panels, same data.

    Left: full fitness range, linear x. Uniform random search sits far below the
    others because its schedules carry many penalty points.
    Right: zoom on the valid-schedule range with a log x-axis, so the early
    evaluations (where the GA overtakes the feasible baseline) are readable.
    """
    data = curves[curves["instance"] == instance]
    fig, (full, zoom) = plt.subplots(1, 2, figsize=(12, 4.5))

    for ax in (full, zoom):
        for method in METHODS:
            rows = data[data["method"] == method]
            if rows.empty:
                continue
            x, mean, std = rows["evals"], rows["mean"], rows["std"].fillna(0)
            ax.fill_between(x, mean - std, mean + std, color=COLORS[method], alpha=0.2, lw=0)
            ax.plot(x, mean, color=COLORS[method], lw=2, label=LABELS[method])
        ax.set_xlabel("Evaluations")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    full.set_ylabel("Best fitness so far (mean of runs, band = ±1 std)")
    full.set_title("Full range")
    full.legend(loc="center right", frameon=False)

    # Zoom: from a bit below the feasible baseline's start to just above the GA's end.
    valid = data[data["method"].isin(["ga", "feasible_random"])]
    top = valid["mean"].max()
    start = data.loc[data["method"] == "feasible_random", "mean"]
    bottom = start.min() if not start.empty else valid["mean"].min()
    margin = 0.1 * (top - bottom) if top > bottom else 0.05
    zoom.set_ylim(bottom - margin, top + margin)
    zoom.set_xscale("log")
    zoom.set_title("Zoom on valid schedules (log x-axis)")

    crossing = overtake_point(curves, instance)
    if crossing is not None:
        zoom.axvline(crossing, color="0.4", ls="--", lw=1)
        zoom.annotate(
            f"GA ahead from {crossing:,} evals",
            xy=(crossing, top + margin), xytext=(6, -14), textcoords="offset points", color="0.3",
        )

    fig.suptitle(f"Convergence on {instance}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_final_fitness(final, path):
    """Each dot is the final best fitness of one run (30 per method per instance).

    Uniform random search is left out: its values (about -150) would squash the
    other two into a line. Its numbers are in the comparison table.
    """
    instances = sorted(final["instance"].unique())
    shown = ["ga", "feasible_random"]
    fig, axes = plt.subplots(1, len(instances), figsize=(5 * len(instances), 4), squeeze=False)
    rng = np.random.default_rng(0)  # only for horizontal jitter of the dots

    for ax, instance in zip(axes[0], instances):
        for position, method in enumerate(shown):
            values = final.loc[(final["instance"] == instance) & (final["method"] == method), "f"]
            if values.empty:
                continue
            jitter = rng.uniform(-0.12, 0.12, len(values))
            ax.scatter(position + jitter, values, s=24, color=COLORS[method], alpha=0.8)
            ax.hlines(values.median(), position - 0.25, position + 0.25, color="0.2", lw=2)
        ax.set_xticks(range(len(shown)), [LABELS[m] for m in shown])
        ax.set_xlim(-0.6, len(shown) - 0.4)
        ax.set_title(instance)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0][0].set_ylabel("Final best fitness per run (line = median)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- markdown


def markdown_table(df, formats):
    """Plain markdown table (avoids an extra dependency). formats: column -> format.

    Missing values (None or NaN) are left as empty cells.
    """

    def cell(value, col):
        if pd.api.types.is_scalar(value) and pd.isna(value):
            return ""
        return formats.get(col, "{}").format(value)

    lines = ["| " + " | ".join(df.columns) + " |", "|" + " --- |" * len(df.columns)]
    for _, row in df.iterrows():
        cells = [cell(row[col], col) for col in df.columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def overtake_table(curves, checkpoints):
    """Per instance: when the GA gets ahead of the feasible baseline for good."""
    rows = []
    for instance in sorted(curves["instance"].unique()):
        per_seed = overtake_per_seed(checkpoints, instance)
        reached = [e for e in per_seed if e is not None]
        rows.append({
            "instance": instance,
            "mean_curve_ahead_from": overtake_point(curves, instance),
            "runs_ahead": len(reached), "runs": len(per_seed),
            "per_run_min": min(reached) if reached else None,
            "per_run_median": float(np.median(reached)) if reached else None,
            "per_run_max": max(reached) if reached else None,
        })  # fmt: skip
    return pd.DataFrame(rows)


def write_summary(path, stats, table, overtake):
    stats_md = stats[[
        "instance", "method_a", "method_b", "median_a", "median_b",
        "U", "p", "p_bonferroni", "significant", "A12", "effect",
    ]]  # fmt: skip
    table_md = table[[
        "instance", "method", "f_mean", "f_std", "f_median", "f_min", "f_max", "mean_f_all",
        "C", "K", "unfilled", "V_double", "V_avail", "frac_meeting_skill", "peak_shortfall",
    ]]  # fmt: skip
    number = "{:.4f}"
    lines = [
        "# S6 analysis summary",
        "",
        "Generated by `experiments/analyze.py` from `results/final_metrics.csv` and",
        "`results/checkpoints.csv`. Do not edit by hand: rerun the script.",
        "Numbers only. The interpretation, written for the default configuration, is in",
        "`reports/comparison_interpretation.md`.",
        "",
        "## Statistical tests",
        "",
        f"Mann-Whitney U, two-sided, on the final best fitness of each run; alpha = {ALPHA}.",
        f"Bonferroni: p multiplied by {len(PAIRS)} (tests per instance). A12 = chance that a run",
        "of method A beats a run of method B (0.5 = no difference, 1 = A always wins).",
        "",
        markdown_table(stats_md, {
            "median_a": number, "median_b": number, "U": "{:.0f}",
            "p": "{:.2e}", "p_bonferroni": "{:.2e}", "A12": "{:.3f}",
        }),  # fmt: skip
        "",
        "## Comparison table (means over runs unless the column says otherwise)",
        "",
        "`mean_f_all` is the mean fitness of every schedule scored in a run, not only the best.",
        "`peak_shortfall` counts only slots with demand 3, which exist only in `release_week`,",
        "so it is 0 on `ordinary_week` for every method by construction.",
        "",
        markdown_table(table_md, {
            "f_mean": number, "f_std": number, "f_median": number, "f_min": number,
            "f_max": number, "mean_f_all": "{:.2f}", "C": "{:.1f}", "K": "{:,.0f}",
            "unfilled": "{:.2f}", "V_double": "{:.2f}", "V_avail": "{:.2f}",
            "frac_meeting_skill": "{:.3f}", "peak_shortfall": "{:.2f}",
        }),  # fmt: skip
        "",
        "## Convergence: when the GA gets ahead of the feasible baseline (`overtake.csv`)",
        "",
        "`mean_curve_ahead_from` = first checkpoint after which the GA's MEAN best-so-far stays",
        "above the feasible baseline's (empty = never). The per-run columns compare GA seed s",
        "with feasible seed s: `runs_ahead` = runs where the GA ends ahead, and min / median /",
        "max of the checkpoint after which it stays ahead.",
        "",
        markdown_table(overtake, {
            "mean_curve_ahead_from": "{:,.0f}", "per_run_min": "{:,.0f}",
            "per_run_median": "{:,.0f}", "per_run_max": "{:,.0f}",
        }),  # fmt: skip
        "",
        "## Figures",
        "",
        "- `convergence_<instance>.png`: mean best-so-far with a ±1 std band, all three methods.",
        "  Left panel full range; right panel zoomed on valid schedules with a log x-axis.",
        "- `final_fitness.png`: every run's final best fitness, GA and feasible baseline.",
        "  Uniform random search is not drawn; its values are in the comparison table.",
        "",
    ]
    path.write_text("\n".join(lines))


# ---------------------------------------------------------------- main


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, default=ROOT / "results",
                        help="folder with final_metrics.csv and checkpoints.csv; outputs go here")
    args = parser.parse_args(argv)
    out = args.results

    final = pd.read_csv(out / "final_metrics.csv")
    checkpoints = pd.read_csv(out / "checkpoints.csv")

    stats = statistical_tests(final)
    table = comparison_table(final)
    curves = convergence_curves(checkpoints)

    stats.to_csv(out / "stats.csv", index=False)
    table.to_csv(out / "comparison_table.csv", index=False)
    for instance in sorted(curves["instance"].unique()):
        plot_convergence(curves, instance, out / f"convergence_{instance}.png")
    plot_final_fitness(final, out / "final_fitness.png")
    overtake = overtake_table(curves, checkpoints)
    overtake.to_csv(out / "overtake.csv", index=False)
    write_summary(out / "analysis_summary.md", stats, table, overtake)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(stats[["instance", "method_a", "method_b", "p_bonferroni", "A12", "effect"]])
    print(f"wrote stats, table, figures and summary to {out}")


if __name__ == "__main__":
    main()
