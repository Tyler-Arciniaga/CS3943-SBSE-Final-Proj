"""Live demo (step S9, spec 3.10): one short GA run on a real instance, shown as it runs.

    python demo.py --instance data/instances/release_week.npz --seed 1 --budget 8000

What it does:
1. Loads the instance from the repo and runs the GA with the frozen settings (S4)
   for `budget` evaluations, printing one line per generation:
   generation, evaluations used, best fitness f, coverage C, wage cost K,
   overtime O and constraint violations of the best schedule so far.
2. Runs the feasible random baseline with the same budget and seed, so the two
   can be compared on equal terms (same number of schedules scored).
3. Saves a convergence plot and a copy of the printed log in results/demo/.

Budget 8,000 (not 4,000 as first planned in spec 3.10): below about 7,000
evaluations the GA can still be behind the feasible baseline, because its first
few thousand evaluations go into removing rule violations (results/small_budget.csv;
reports/instance_interpretation.md, "Where the search fails outright: small budgets"). At 8,000 it is ahead in all 30 seeds.

--pace adds a short pause after each printed generation so the audience can follow
the log. It only slows the printing; the search and its result are unchanged, and
the time the search itself took is printed at the end. --pace 0 = no pause.
"""

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only (no window to get stuck on during the demo)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from experiments.analyze import COLORS, LABELS  # noqa: E402
from src.fitness import evaluate  # noqa: E402
from src.ga import POP_SIZE, run_ga  # noqa: E402
from src.instance import load_instance  # noqa: E402
from src.random_search import run_feasible_random_search  # noqa: E402

DEFAULT_INSTANCE = ROOT / "data" / "instances" / "release_week.npz"
DEFAULT_BUDGET = 8_000
DEFAULT_PACE = (
    0.13  # seconds per printed generation: 160 generations -> about 21 s of pauses
)

HEADER = (
    f"{'gen':>4} {'evals':>6} {'best f':>10} {'C':>7} {'K ($)':>7} {'O':>4} {'viol':>5}"
)


class Log:
    """Prints to the terminal and keeps every line, to save as the fallback output."""

    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text, flush=True)  # flush: show each line immediately during the live run
        self.lines.append(text)

    def save(self, path):
        path.write_text("\n".join(self.lines) + "\n")


def generation_line(generation, m):
    """One log line for the best schedule after a generation. m = evaluate(best_x)."""
    violations = int(m["V_double"] + m["V_avail"])
    return (f"{generation:>4} {generation * POP_SIZE:>6} {m['f']:>10.4f} {m['C']:>7.0f} "
            f"{m['K']:>7,.0f} {m['O']:>4.0f} {violations:>5}")  # fmt: skip


def first_lead(ga, rival):
    """Evaluations after which the GA's best-so-far stays above the rival's (None if never)."""
    ahead = ga.best_so_far > rival.best_so_far
    if not ahead[-1]:
        return None
    behind = np.flatnonzero(~ahead)
    return int(ga.checkpoints[0 if len(behind) == 0 else behind[-1] + 1])


def full_experiment_reference(name, path=ROOT / "results" / "final_metrics.csv"):
    """One line with the GA's mean result in the full experiment (S5), if it exists.

    The demo budget is 8,000; the experiments used 100,000 per run. This line
    reminds the audience how much further the same GA gets with the full budget.
    """
    if not path.exists():
        return None
    final = pd.read_csv(path)
    runs = final[(final["instance"] == name) & (final["method"] == "ga")]
    if runs.empty:
        return None
    return (f"Full experiment for comparison ({int(runs['budget'].iloc[0]):,} evaluations, "
            f"{len(runs)} seeds, GA mean): f {runs['f'].mean():.4f}, C {runs['C'].mean():.0f}, "
            f"K ${runs['K'].mean():,.0f}, unfilled {runs['unfilled'].mean():.1f}, "
            f"slots meeting skill {runs['frac_meeting_skill'].mean():.1%}.")  # fmt: skip


def plot_convergence(ga, baseline, title, path):
    """Best-so-far fitness against evaluations, GA vs feasible baseline.

    Left: full range (the GA starts far below 0 because of violation penalties).
    Right: zoom on valid schedules (f >= 0), where the two methods actually compete.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax in axes:
        for result, method in [(ga, "ga"), (baseline, "feasible_random")]:
            ax.plot(result.checkpoints, result.best_so_far, color=COLORS[method], lw=2,
                    label=LABELS[method])  # fmt: skip
        ax.set_xlabel("Evaluations (schedules scored)")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Best fitness so far")
    axes[0].set_title("Full range")
    axes[0].legend(frameon=False, loc="lower right")
    # Zoom from just below the lowest valid value, so the gap between methods is visible.
    valid = np.concatenate([r.best_so_far[r.best_so_far >= 0] for r in (ga, baseline)])
    axes[1].set_ylim(max(0, valid.min() - 0.02), valid.max() + 0.02)
    axes[1].set_title("Zoom: valid schedules (f >= 0)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--instance", type=Path, default=DEFAULT_INSTANCE)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--budget",
        type=int,
        default=DEFAULT_BUDGET,
        help=f"evaluations per method, a multiple of {POP_SIZE}",
    )
    parser.add_argument(
        "--pace",
        type=float,
        default=DEFAULT_PACE,
        help="pause in seconds after each printed generation (0 = none)",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "demo")
    args = parser.parse_args(argv)

    # Check the inputs before starting, so a typo fails with a clear message.
    if not args.instance.exists():
        parser.error(f"instance file not found: {args.instance}")
    if args.budget <= 0 or args.budget % POP_SIZE != 0:
        parser.error(
            f"--budget must be a positive multiple of the population size {POP_SIZE}"
        )
    args.out.mkdir(parents=True, exist_ok=True)

    inst = load_instance(args.instance)
    log = Log()
    log(f"Instance {inst.name}: {inst.n_employees} employees, {inst.n_slots} slots "
        f"(7 days x 12 hours x 4 work streams)")  # fmt: skip
    log(f"Search space: {inst.n_employees + 1}^{inst.n_slots} schedules")
    log(f"GA: population {POP_SIZE}, budget {args.budget:,} evaluations "
        f"= {args.budget // POP_SIZE} generations, seed {args.seed}")  # fmt: skip
    log(
        "Each line: best schedule so far. f = fitness (higher is better), C = coverage,"
    )
    log(
        "K = wage cost, O = overtime hours, viol = double-bookings + day-off assignments."
    )
    log()
    log(HEADER)

    def on_generation(generation, best_x):
        # Called by run_ga after each generation with the population's best schedule.
        log(generation_line(generation, evaluate(best_x, inst)))
        if args.pace > 0:
            time.sleep(args.pace)

    start = time.perf_counter()
    ga = run_ga(inst, args.budget, args.seed, on_generation=on_generation)
    ga_seconds = time.perf_counter() - start - args.pace * (args.budget // POP_SIZE)

    start = time.perf_counter()
    baseline = run_feasible_random_search(inst, args.budget, args.seed)
    baseline_seconds = time.perf_counter() - start

    m, b = ga.metrics, baseline.metrics
    log()
    log(f"Same budget for both: GA scored {ga.n_evals:,} schedules, "
        f"feasible random search {baseline.n_evals:,}.")  # fmt: skip
    log(f"{'':28} {'GA':>10} {'Feasible random':>16}")
    rows = [
        ("best fitness f", "{:.4f}", "f"),
        ("coverage C", "{:.0f}", "C"),
        ("wage cost K ($)", "{:,.0f}", "K"),
        ("overtime O (hours)", "{:.0f}", "O"),
        ("violations", "{:.0f}", None),
        ("unfilled slots", "{:.0f}", "unfilled"),
        ("slots meeting required skill", "{:.1%}", "frac_meeting_skill"),
        ("shortfall at peak (d = 3)", "{:.0f}", "peak_shortfall"),
    ]
    for label, fmt, key in rows:
        ga_value = m["V_double"] + m["V_avail"] if key is None else m[key]
        baseline_value = b["V_double"] + b["V_avail"] if key is None else b[key]
        log(f"{label:28} {fmt.format(ga_value):>10} {fmt.format(baseline_value):>16}")

    lead = first_lead(ga, baseline)
    log()
    if lead is None:
        log("The GA did not get ahead of the feasible baseline within this budget.")
    else:
        log(
            f"The GA is ahead of the feasible baseline for good from {lead:,} evaluations on."
        )
    reference = full_experiment_reference(inst.name)
    if reference:
        log(reference)
    log(f"Search time: GA {ga_seconds:.1f} s, feasible random search {baseline_seconds:.1f} s "
        f"(printing pauses not counted).")  # fmt: skip

    stem = f"demo_{inst.name}_seed{args.seed}"
    plot_path = args.out / f"{stem}.png"
    plot_convergence(
        ga,
        baseline,
        f"{inst.name}, seed {args.seed}, budget {args.budget:,}",
        plot_path,
    )
    log_path = args.out / f"{stem}.txt"
    log(
        f"Saved convergence plot: {plot_path.relative_to(ROOT) if plot_path.is_relative_to(ROOT) else plot_path}"
    )
    log(
        f"Saved this log:         {log_path.relative_to(ROOT) if log_path.is_relative_to(ROOT) else log_path}"
    )
    log.save(log_path)
    return ga, baseline


if __name__ == "__main__":
    main()
