"""Instance-level analysis (step S8): why the GA succeeds or stalls on each instance.

Run after the main experiments (S5):
    python experiments/analyze_instances.py

Uses only existing results (final_metrics.csv, checkpoints.csv, best_schedules.npz)
and the instance files. Writes to results/:
- shortfall_slots.csv        every slot left below its required skill (or empty)
                             in the final GA schedule of every run
- shortfall_by_demand.csv    share of slots left short, per instance and demand d
- shortfall_by_demand.png    the same as a bar chart
- small_budget.csv           GA vs feasible random search at small budgets
- instance_analysis.md       the numbers above and per-instance facts, as tables.
                             Numbers only: the interpretation is in
                             reports/instance_interpretation.md.

Key idea used below, the "exchange rate" of the fitness:
f = 0.6 * C_norm - 0.3 * K_norm - ... means one coverage point (one unit of C) is
worth as much fitness as (0.6 / C_range) / (0.3 / K_max) dollars of wages. A
shortfall point at demand d costs lambda * d coverage points. So the GA should
only pay for a better (more expensive) employee in a slot when the shortfall it
removes is worth more dollars than the wage difference.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from data.generate_instances import LEVELS  # noqa: E402
from experiments.analyze import markdown_table  # noqa: E402
from src.fitness import LAMBDA, OVERTIME_THRESHOLD, W_COST, W_COVERAGE, evaluate  # noqa: E402
from src.instance import load_instance  # noqa: E402

INSTANCES = ["ordinary_week", "release_week"]
# Budgets (evaluations) for the small-budget comparison. 4,000 is the demo budget
# first planned in spec 3.10; 100,000 is the full experiment budget B.
SMALL_BUDGETS = [2_000, 4_000, 6_000, 8_000, 10_000, 20_000, 100_000]
DEMO_BUDGET = 4_000
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
STREAMS = ["incident", "triage", "review", "QA"]
# Wage per seniority level, read from the generator so there is one source of truth.
WAGE_OF = {level: config["wage"] for level, config in LEVELS.items()}
# One color per instance: slots 4 and 5 of the reference palette, so they do not
# clash with the method colors (slots 1-3) used in the other figures.
INSTANCE_COLORS = {"ordinary_week": "#f2a600", "release_week": "#ee7fac"}
METRICS = ["f", "C", "K", "O", "V_double", "V_avail", "unfilled",
           "frac_meeting_skill", "peak_shortfall"]  # fmt: skip


# ---------------------------------------------------------------- building blocks


def shortfall_per_slot(x, inst):
    """Shortfall of every slot (spec 3.3): r - skill if filled, 2r if empty."""
    x = np.asarray(x)
    skill = inst.skill[x, inst.stream]
    return np.where(x == 0, 2 * inst.r, np.maximum(0, inst.r - skill))


def dollars_per_coverage_point(inst):
    """Wage dollars that weigh the same in f as one unit of coverage C."""
    b = inst.bounds
    return (W_COVERAGE / (b.C_best - b.C_worst)) / (W_COST / b.K_max)


def shortfall_slots(schedules, inst):
    """One row per short slot, over all runs. schedules: {seed: schedule}."""
    rows = []
    for seed, x in schedules.items():
        short = shortfall_per_slot(x, inst)
        for i in np.nonzero(short)[0]:
            rows.append({
                "seed": seed, "slot": int(i), "day": DAYS[inst.day[i]], "hour": int(inst.hour[i]),
                "stream": STREAMS[inst.stream[i]], "r": int(inst.r[i]), "d": int(inst.d[i]),
                "employee": int(x[i]), "shortfall": int(short[i]),
            })  # fmt: skip
    columns = ["seed", "slot", "day", "hour", "stream", "r", "d", "employee", "shortfall"]
    return pd.DataFrame(rows, columns=columns)


def capable_employees(inst, slot):
    """Employees available that day whose skill meets the slot's requirement."""
    day, stream, r = inst.day[slot], inst.stream[slot], inst.r[slot]
    return [e for e in range(1, inst.n_employees + 1)
            if inst.avail[e, day] and inst.skill[e, stream] >= r]  # fmt: skip


def best_fix(x, inst, slot):
    """Put the cheapest capable employee who is free that hour into `slot`.

    Returns (employee, change in f) or (None, None) if nobody is free. A negative
    change means the GA was right not to make this move.
    """
    row = slice(slot - slot % 4, slot - slot % 4 + 4)  # the 4 slots of the same hour
    busy = set(x[row]) - {x[slot]}
    free = [e for e in capable_employees(inst, slot) if e not in busy]
    if not free:
        return None, None
    employee = min(free, key=lambda e: inst.wage[e])
    fixed = x.copy()
    fixed[slot] = employee
    return employee, evaluate(fixed, inst)["f"] - evaluate(x, inst)["f"]


def evals_to_reach(curve, target):
    """First checkpoint (evaluations) where best-so-far >= target; NaN if never."""
    reached = curve.loc[curve["best_so_far"] >= target, "evals"]
    return int(reached.iloc[0]) if len(reached) else np.nan


def convergence_table(checkpoints, instance):
    """Per GA run: evaluations until valid (f >= 0), 95% and 99% of final, last gain."""
    rows = []
    ga = checkpoints[(checkpoints["instance"] == instance) & (checkpoints["method"] == "ga")]
    for seed, curve in ga.groupby("seed"):
        final = curve["best_so_far"].iloc[-1]
        # "95% of final" only makes sense for a positive final f (a valid schedule).
        rows.append({
            "seed": seed,
            "valid": evals_to_reach(curve, 0.0),  # no violations left (each costs 2)
            "95%": evals_to_reach(curve, 0.95 * final) if final > 0 else np.nan,
            "99%": evals_to_reach(curve, 0.99 * final) if final > 0 else np.nan,
            "last_gain": evals_to_reach(curve, final - 1e-12),
        })
    return pd.DataFrame(rows)


def hours_table(schedules, inst):
    """Hours per employee in each run's final schedule (rows = runs)."""
    return np.array([np.bincount(x, minlength=inst.n_employees + 1)[1:] for x in schedules.values()])


# ---------------------------------------------------------------- per instance


def analyze_instance(instance, final, checkpoints, best):
    inst = load_instance(ROOT / "data" / "instances" / f"{instance}.npz")
    runs = final[(final["instance"] == instance) & (final["method"] == "ga")].sort_values("f")
    schedules = {int(s): best[f"{instance}/ga/{s}"] for s in runs["seed"]}
    n_runs = len(schedules)
    short = shortfall_slots(schedules, inst)
    rate = dollars_per_coverage_point(inst)

    # Share of slots left short at each demand level (mean over runs).
    by_demand = []
    for d in sorted(np.unique(inst.d)):
        n_slots = int((inst.d == d).sum())
        n_short = int((short["d"] == d).sum())
        by_demand.append({
            "instance": instance, "d": d, "slots": n_slots,
            "short_per_run": n_short / n_runs, "share_short": n_short / n_runs / n_slots,
            "shortfall_point_worth_usd": LAMBDA * d * rate,
        })  # fmt: skip

    # Where the shortfall sits (mean shortfall points per run).
    by_stream = (short.groupby("stream")["shortfall"].sum() / n_runs).reindex(STREAMS, fill_value=0)
    by_day = (short.groupby("day")["shortfall"].sum() / n_runs).reindex(DAYS, fill_value=0)

    # The slot left short most often, and what fixing it in the best run would do.
    counts = short.groupby("slot").size().sort_values(ascending=False)
    top_slot = int(counts.index[0])
    best_seed = int(runs["seed"].iloc[-1])
    fix_employee, fix_delta = best_fix(schedules[best_seed], inst, top_slot)

    # Incident response at r >= 4: slots per day against capable people available.
    strong_incident = [e for e in range(1, inst.n_employees + 1) if inst.skill[e, 0] >= 4]
    incident_rows = []
    for day in range(7):
        mask = (inst.day == day) & (inst.stream == 0)
        incident_rows.append({
            "day": DAYS[day], "slots_r>=4": int((inst.r[mask] >= 4).sum()),
            "capable_available": [e for e in strong_incident if inst.avail[e, day]],
            "shortfall_per_run": float(short.loc[(short["day"] == DAYS[day])
                                                 & (short["stream"] == "incident"), "shortfall"].sum() / n_runs),
        })  # fmt: skip

    hours = hours_table(schedules, inst)
    level_of = {e: lvl for lvl, w in WAGE_OF.items() for e in range(1, inst.n_employees + 1)
                if inst.wage[e] == w}  # fmt: skip
    mean_hours_by_level = {lvl: hours[:, [e - 1 for e in level_of if level_of[e] == lvl]].mean()
                           for lvl in WAGE_OF}  # fmt: skip
    at_cap = (hours == OVERTIME_THRESHOLD).sum(axis=0)  # runs where employee e has exactly 40 h

    return {
        "inst": inst, "runs": runs, "short": short, "rate": rate,
        "by_demand": pd.DataFrame(by_demand), "by_stream": by_stream, "by_day": by_day,
        "top_slot": top_slot, "top_slot_runs": int(counts.iloc[0]), "best_seed": best_seed,
        "fix_employee": fix_employee, "fix_delta": fix_delta,
        "incident": pd.DataFrame(incident_rows), "conv": convergence_table(checkpoints, instance),
        "hours_by_level": mean_hours_by_level, "at_cap": at_cap, "max_hours": int(hours.max()),
    }


def small_budget_table(checkpoints, budgets=SMALL_BUDGETS):
    """GA against feasible random search if the runs had stopped early.

    Uses the best-so-far curves (one checkpoint every 100 evaluations), so
    "stopping at budget b" = reading each run's best-so-far at checkpoint b.
    Runs are paired by seed: GA seed s against feasible seed s.
    """
    rows = []
    for instance in INSTANCES:
        data = checkpoints[checkpoints["instance"] == instance]
        for budget in budgets:
            at = data[data["evals"] == budget]
            if at.empty:  # budget not reached in these runs (e.g. a short test run)
                continue
            ga = at[at["method"] == "ga"].set_index("seed")["best_so_far"]
            feasible = at[at["method"] == "feasible_random"].set_index("seed")["best_so_far"]
            ga, feasible = ga.align(feasible, join="inner")
            rows.append({
                "instance": instance, "budget": budget,
                "ga_mean": ga.mean(), "feasible_mean": feasible.mean(),
                "ga_valid_runs": int((ga >= 0).sum()),  # no violations left
                "ga_ahead_runs": int((ga > feasible).sum()), "runs": len(ga),
            })  # fmt: skip
    columns = ["instance", "budget", "ga_mean", "feasible_mean", "ga_valid_runs", "ga_ahead_runs", "runs"]
    return pd.DataFrame(rows, columns=columns)


def small_budget_section(table):
    """Markdown section: GA against feasible random search at small budgets."""
    if table.empty:  # runs too short to say anything
        return []
    lines = [
        "## Small budgets: GA vs feasible random search (`small_budget.csv`)",
        "",
        "Each row reads every run's best-so-far at that budget; GA seed s is compared with",
        "feasible seed s. `ga_valid_runs` = GA runs whose best schedule has no violations yet;",
        "`ga_ahead_runs` = runs where the GA's best f is higher than the feasible baseline's.",
        "The checkpoint after which the GA stays ahead is in `overtake.csv` (from `analyze.py`).",
        "",
        markdown_table(table, {"ga_mean": "{:.4f}", "feasible_mean": "{:.4f}"}),
        "",
    ]
    # How much each method still gains between the demo budget and the last checkpoint.
    first, last = DEMO_BUDGET, table["budget"].max()
    if first in set(table["budget"]) and last > first:
        start = table[table["budget"] == first].set_index("instance")
        end = table[table["budget"] == last].set_index("instance")
        gains = pd.DataFrame({
            "instance": start.index, "from_budget": first, "to_budget": last,
            "ga_gain": (end["ga_mean"] - start["ga_mean"]).to_numpy(),
            "feasible_gain": (end["feasible_mean"] - start["feasible_mean"]).to_numpy(),
        })  # fmt: skip
        lines += [
            f"Gain in mean best f between {first:,} evaluations (the demo budget first planned",
            "in spec 3.10) and the last checkpoint:",
            "",
            markdown_table(gains, {"ga_gain": "{:.4f}", "feasible_gain": "{:.4f}"}),
            "",
        ]
    return lines


# ---------------------------------------------------------------- outputs


def plot_shortfall_by_demand(by_demand, path):
    """Share of slots the GA leaves short, by demand level, one bar per instance."""
    fig, ax = plt.subplots(figsize=(6, 4))
    width = 0.38
    for k, (instance, group) in enumerate(by_demand.groupby("instance", sort=False)):
        xs = group["d"] - 1 + (k - 0.5) * width
        bars = ax.bar(xs, 100 * group["share_short"], width - 0.03, color=INSTANCE_COLORS[instance],
                      label=instance)
        ax.bar_label(bars, fmt="%.1f%%", fontsize=8, color="#191919", padding=2)
    ax.set_xticks([0, 1, 2], ["d = 1 (normal)", "d = 2 (sprint end)", "d = 3 (release peak)"])
    ax.set_ylabel("Slots left below required skill (% per run)")
    ax.set_title("GA final schedules: where shortfall is left (mean of 30 runs)")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def employee_label(inst, e):
    level = {w: lvl for lvl, w in WAGE_OF.items()}[int(inst.wage[e])]
    return f"#{e} ({level}, ${int(inst.wage[e])})"


def facts_table(pairs):
    """Two-column markdown table from (item, value) pairs."""
    return markdown_table(pd.DataFrame(pairs, columns=["item", "value"]), {})


def instance_facts(name, a):
    """Numbers per instance, as tables. No interpretation (see reports/)."""
    inst, runs, conv = a["inst"], a["runs"], a["conv"]
    slot = a["top_slot"]
    holders = a["short"][a["short"]["slot"] == slot]["employee"].value_counts()
    worst, best = runs.iloc[0], runs.iloc[-1]
    busiest = int(np.argmax(a["at_cap"])) + 1
    by_place = pd.DataFrame({
        "day": DAYS, "shortfall_per_run": a["by_day"].to_numpy(),
    })  # fmt: skip
    by_stream = pd.DataFrame({
        "stream": STREAMS, "shortfall_per_run": a["by_stream"].to_numpy(),
    })  # fmt: skip
    incident = a["incident"].assign(
        capable_available=lambda t: t["capable_available"].apply(
            lambda es: ", ".join(employee_label(inst, e) for e in es) or "nobody"))
    hours = pd.DataFrame({
        "level": list(a["hours_by_level"]), "wage": [WAGE_OF[lvl] for lvl in a["hours_by_level"]],
        "mean_hours_per_person": list(a["hours_by_level"].values()),
    })  # fmt: skip
    seeds = pd.DataFrame([
        {"run": "lowest f", "seed": int(worst.seed), "f": worst.f, "C": worst.C, "K": worst.K,
         "unfilled": worst.unfilled},
        {"run": "highest f", "seed": int(best.seed), "f": best.f, "C": best.C, "K": best.K,
         "unfilled": best.unfilled},
    ])  # fmt: skip
    fix = (
        [("cheapest capable employee free that hour, in the highest-f run",
          employee_label(inst, a["fix_employee"])),
         ("change in f if they are put there", f"{a['fix_delta']:+.5f}")]
        if a["fix_employee"] else
        [("cheapest capable employee free that hour, in the highest-f run", "nobody")]
    )  # fmt: skip
    return [
        f"### `{name}`",
        "",
        "Fitness exchange rate and wages (see the definition at the top of this file):",
        "",
        facts_table([
            ("wage dollars per coverage point", f"{a['rate']:.2f}"),
            *[(f"wage of a {lvl}", f"${w}") for lvl, w in WAGE_OF.items()],
        ]),
        "",
        "Shortfall points per run, by day and by stream:",
        "",
        markdown_table(by_place, {"shortfall_per_run": "{:.2f}"}),
        "",
        markdown_table(by_stream, {"shortfall_per_run": "{:.2f}"}),
        "",
        "The slot left short in the most runs (`capable` = available that day with skill >= r):",
        "",
        facts_table([
            ("slot", slot),
            ("day, hour, stream", f"{DAYS[inst.day[slot]]}, hour {inst.hour[slot]}, "
                                  f"{STREAMS[inst.stream[slot]]}"),
            ("r, d", f"{inst.r[slot]}, {inst.d[slot]}"),
            ("runs where it is short", f"{a['top_slot_runs']} of {len(runs)}"),
            ("capable employees that day",
             ", ".join(employee_label(inst, e) for e in capable_employees(inst, slot)) or "nobody"),
            ("who the GA puts there (runs)",
             ", ".join(f"{employee_label(inst, e)}: {n}" for e, n in holders.items())),
            ("highest-f run (seed)", a["best_seed"]),
            *fix,
        ]),
        "",
        f"Incident response (stream 0): {sum(inst.skill[1:, 0] >= 4)} employees have incident "
        "skill >= 4. Per day:",
        "",
        markdown_table(incident, {"shortfall_per_run": "{:.2f}"}),
        "",
        "Hours worked in the final schedules:",
        "",
        markdown_table(hours, {"mean_hours_per_person": "{:.1f}"}),
        "",
        facts_table([
            ("overtime threshold (h)", OVERTIME_THRESHOLD),
            (f"employee most often at exactly {OVERTIME_THRESHOLD} h", employee_label(inst, busiest)),
            ("their incident skill", int(inst.skill[busiest, 0])),
            (f"runs where they have exactly {OVERTIME_THRESHOLD} h", f"{a['at_cap'][busiest - 1]} of {len(runs)}"),
            ("most hours of any employee in any run", a["max_hours"]),
        ]),
        "",
        "Spread across seeds and convergence (evaluations, median over runs unless noted):",
        "",
        markdown_table(seeds, {"f": "{:.4f}", "C": "{:.0f}", "K": "{:,.0f}", "unfilled": "{:.0f}"}),
        "",
        facts_table([
            ("evaluations until no violations, median", f"{conv['valid'].median():,.0f}"),
            ("evaluations until no violations, max", f"{conv['valid'].max():,.0f}"),
            ("evaluations until 95% of final f", f"{conv['95%'].median():,.0f}"),
            ("evaluations until 99% of final f", f"{conv['99%'].median():,.0f}"),
            ("evaluations until the last improvement", f"{conv['last_gain'].median():,.0f}"),
        ]),
        "",
    ]


def write_report(path, final, results, by_demand, small_budget):
    ga = final[final["method"] == "ga"].groupby("instance")[METRICS].mean().reset_index()
    n_runs = final[final["method"] == "ga"].groupby("instance").size().max()
    budget = final.loc[final["method"] == "ga", "budget"].max()
    lines = [
        "# S8 instance-level analysis",
        "",
        "Generated by `experiments/analyze_instances.py`. Rerun it instead of editing.",
        f"All numbers are from the GA's final best schedules ({n_runs} runs per instance,",
        f"B = {budget:,}) unless a section says otherwise. Numbers only. The interpretation,",
        "written for the default configuration, is in `reports/instance_interpretation.md`.",
        "",
        "Exchange rate of the fitness: f = 0.6 * C_norm - 0.3 * K_norm - ..., so one coverage",
        "point weighs as much in f as (0.6 / (C_best - C_worst)) / (0.3 / K_max) wage dollars.",
        "One shortfall point at demand d costs lambda * d coverage points.",
        "",
        "## GA final schedules, both instances (means over runs)",
        "",
        markdown_table(ga, {"f": "{:.4f}", "C": "{:.1f}", "K": "{:,.0f}", "O": "{:.1f}",
                            "V_double": "{:.2f}", "V_avail": "{:.2f}", "unfilled": "{:.2f}",
                            "frac_meeting_skill": "{:.3f}", "peak_shortfall": "{:.2f}"}),
        "",
        "## Shortfall by demand level (`shortfall_by_demand.csv`, `shortfall_by_demand.png`)",
        "",
        "`short_per_run` = slots left below the required skill (or empty), mean per run.",
        "`shortfall_point_worth_usd` = wage dollars that weigh the same in f as removing",
        "one shortfall point at that demand level (lambda * d * dollars per coverage point).",
        "",
        markdown_table(by_demand, {"short_per_run": "{:.2f}", "share_short": "{:.4f}",
                                   "shortfall_point_worth_usd": "{:.1f}"}),
        "",
    ]
    lines += small_budget_section(small_budget)
    lines += ["## Numbers per instance", ""]
    for name in INSTANCES:
        lines += instance_facts(name, results[name])
    lines += [
        "## Figures and files used",
        "",
        "- `shortfall_by_demand.png`",
        "- `shortfall_slots.csv` (every short slot of every GA run), `final_metrics.csv`,",
        "  `checkpoints.csv`, `best_schedules.npz`, `small_budget.csv`",
    ]
    path.write_text("\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, default=ROOT / "results",
                        help="folder with the S5 outputs; outputs go here too")
    args = parser.parse_args(argv)
    out = args.results

    final = pd.read_csv(out / "final_metrics.csv")
    checkpoints = pd.read_csv(out / "checkpoints.csv")
    with np.load(out / "best_schedules.npz") as data:
        best = {key: data[key] for key in data.files}

    results = {name: analyze_instance(name, final, checkpoints, best) for name in INSTANCES}
    by_demand = pd.concat([results[n]["by_demand"] for n in INSTANCES], ignore_index=True)
    slots = pd.concat([results[n]["short"].assign(instance=n) for n in INSTANCES], ignore_index=True)

    by_demand.to_csv(out / "shortfall_by_demand.csv", index=False)
    slots.to_csv(out / "shortfall_slots.csv", index=False)
    small_budget = small_budget_table(checkpoints)
    small_budget.to_csv(out / "small_budget.csv", index=False)
    plot_shortfall_by_demand(by_demand, out / "shortfall_by_demand.png")
    write_report(out / "instance_analysis.md", final, results, by_demand, small_budget)
    print(f"wrote instance_analysis.md, shortfall CSVs and figure to {out}")


if __name__ == "__main__":
    main()
