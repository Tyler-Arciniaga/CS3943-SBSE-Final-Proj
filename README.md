# Search-Based Staffing of a Software Team

A genetic algorithm (GA) assigns 20 employees to the hourly slots of 4 work streams (incident
response, support triage, code review, QA) over one week. It maximizes skill coverage of demand
while keeping total wage cost and overtime low. Methods compared:

| Name in the report | Name in the code and CSV files | File | What it is |
| --- | --- | --- | --- |
| **F-GA** (main method) | `ga_feasible` | `src/feasible_ga.py` | GA whose operators never add a rule violation |
| P-GA | `ga` | `src/ga.py` | the same GA with standard operators; only the penalty handles violations |
| FRS | `feasible_random` | `src/random_search.py` | random search over valid schedules only |
| RS | `random` | `src/random_search.py` | uniform random search |
| Greedy | `greedy` | `src/greedy.py` | one pass, best allowed employee per slot |
| Optimum | `exact` | `src/exact.py` | proven optimum by integer programming |

The first four are run with the same evaluation budget (100,000 schedules scored per run, 30 runs).
Greedy and the optimum are deterministic references.

- Problem: 7 days x 12 hours x 4 streams = 336 slots. A schedule is an integer vector `x` of
  length 336, where `x[i]` is an employee ID (1 to 20) or 0 for an unfilled slot. The search
  space has 21^336 possible schedules (includes both valid and invalid schedules).
- Fitness (to maximize): `f(x) = 0.6 * C_norm - 0.3 * K_norm - 0.1 * O_norm - P(x)`, with
  demand-weighted asymmetric coverage `C`, wage cost `K`, overtime `O` and a penalty function `P` for
  double-booking and unavailability. The full definition is in the report and in
  `src/fitness.py`. (`project_abstract.md` is the original proposal and predates F-GA.)
- Instances: `ordinary_week` and `release_week` in `data/instances/`. They have the same team
  and differ only in demand across the hours.

## Setup

Python 3.11 (tested with 3.11.5). From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest                   # 165 tests, up to a minute
```

NOTE: Run every command below from the project root, with the virtual environment active.

## Running the search

### Live demo (one P-GA run, about 25 seconds)

```bash
python demo.py
python demo.py --instance data/instances/ordinary_week.npz --seed 3 --budget 8000 --pace 0
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--instance` | `data/instances/release_week.npz` | instance file to solve |
| `--seed` | `1` | random seed (same seed = same result) |
| `--budget` | `8000` | evaluations per method; must be a multiple of the population size (50) |
| `--pace` | `0.13` | pause in seconds after each printed generation, so the log can be watched; `0` = none |
| `--out` | `results/demo/` | where the log and plot are saved |

The demo prints one line per generation (evaluations used, best fitness `f`, coverage `C`, wage
cost `K`, overtime `O`, number of violations). Then it runs the feasible random baseline with the same
budget and seed and prints both results side by side. It saves the log and a convergence plot
to `results/demo/demo_<instance>_seed<seed>.txt` and `.png`.

### Running via Python code

```python
from src.instance import load_instance
from src.feasible_ga import run_ga_feasible  # F-GA, the main method
from src.ga import run_ga                    # P-GA
from src.random_search import run_random_search, run_feasible_random_search

inst = load_instance("data/instances/release_week.npz")
result = run_ga_feasible(inst, budget=100_000, seed=0)  # about 10 seconds
print(result.metrics)
```

## Changing parameters

| What | Where | Default value |
| --- | --- | --- |
| F-GA: swaps per child, reassign probability | `src/feasible_ga.py` (`N_SWAPS`, `REASSIGN_PROB`), or as arguments to `run_ga_feasible` | 1, 1.0 |
| Population size and crossover probability (both GAs); P-GA's swaps per child and reassign probability | `src/ga.py` (`POP_SIZE`, `N_SWAPS`, `REASSIGN_PROB`, `CROSSOVER_PROB`), or as arguments to `run_ga` | 50, 1, 0.1, 0.9 |
| Evaluation budget per run (all methods) | `src/run_result.py` (`BUDGET`), or `--budget` on the scripts | 100,000 |
| Checkpoint interval for convergence curves | `src/run_result.py` (`CHECKPOINT_EVERY`) | 100 evaluations |
| Fitness weights, coverage `lambda`, penalty multiplier `M`, overtime threshold | `src/fitness.py` (`W_COVERAGE`, `W_COST`, `W_OVERTIME`, `LAMBDA`, `PENALTY_M`, `OVERTIME_THRESHOLD`) | 0.6, 0.3, 0.1, 3, 2, 40 h |
| Team, wages, skills, days off, demand pattern, instance seed | config block at the top of `data/generate_instances.py` | see file |
| Seeds, instances, methods of the experiment | `--seeds`, `--instances`, `--methods` on `experiments/run_experiments.py` | 0-29, both instances, and P-GA, RS and FRS. Add F-GA with `--methods ga_feasible` |

How the default values were chosen (tuning runs on seeds 100-109, kept separate from the
experiment seeds 0-29) is recorded in `DECISIONS.md`, sections "Pilot: frozen configuration",
"Population and crossover sweep", "Feasibility-preserving operators" and "Population and
crossover sweep for F-GA".
After changing a parameter, run `python -m pytest`. What to expect:

- **Fitness constants** (`src/fitness.py`): the hand-computed tests (for example
  `test_hand_computed_schedule` in `tests/test_fitness.py`) fail on purpose. Their expected
  values were worked out by hand for the current constants, so a change to the fitness never
  goes unnoticed. If the change is intended, redo the hand calculation and update the values.
- **Generator config** (`data/generate_instances.py`): run `python data/generate_instances.py`
  first, or `test_saved_file_matches_generator` fails because the saved `.npz` files no longer
  match the generator. After regenerating, the instance tests check that the new instances still
  follow the design rules (team makeup, every hour can be fully staffed, overtime bound).
- **GA settings and budget**: not fixed by any test. The budget must be a multiple of the
  population size.

## Reproducing the experiments

All randomness is seeded: the instances (seed 2), the experiment runs (seeds 0-29, the same
list for every method), the tuning runs (seeds 100-109) and the landscape sampling (seed 0). The
steps below rebuild every result file and figure in `results/`.

```bash
# 1. Instances (already committed; regenerating without changing the generator gives identical files)
python data/generate_instances.py

# 2. Tuning pilot: P-GA variants on release_week, seeds 100-102  -> results/pilot.csv
python experiments/pilot.py

# 2b. Tuning sweep for P-GA: population 20-400 and crossover 0.1-1.0, seeds 100-109, with
#     Mann-Whitney U and A12 against the frozen values (~8 minutes)
#     -> results/tuning_sweep.csv, results/tuning_sweep_stats.csv
python experiments/tuning_sweep.py

#     The same sweep for F-GA, the main method (about 15 minutes)
#     -> results/feasible_tuning_sweep.csv, results/feasible_tuning_sweep_stats.csv
python experiments/tuning_sweep.py --ga ga_feasible

# Tuning of F-GA (feasibility-preserving operators), seeds 100-109 (about 12 min)
#     -> results/feasible_pilot.csv, results/feasible_pilot_stats.csv
python experiments/feasible_pilot.py

# 3. Main experiment: P-GA, FRS and RS x 2 instances x 30 seeds, 100,000 evaluations each
#    (180 runs, ~10 minutes)
python experiments/run_experiments.py

# 4. Naive-fitness ablation of P-GA: P-GA with the naive fitness, release_week, 30 seeds
#    (about 3 minutes) -> results/ablation/
python experiments/run_experiments.py --methods ga_naive --instances release_week --out results/ablation

# 4b. Main experiment, F-GA (the main method), both instances, 30 seeds (about 9 minutes)
python experiments/run_experiments.py --methods ga_feasible --out results/feasible_ga

# 4c. Greedy and exact (integer programming) baselines, compared with the saved P-GA and F-GA
#     results from steps 3 and 4b (a few seconds)
#     -> results/baselines.csv
python experiments/run_baselines.py

# 4d. Weight sweep: 7 coverage/cost splits, exact + greedy + F-GA with 10 seeds (about 15 minutes)
#     -> results/weight_sweep.csv, weight_sweep_summary.csv, weight_sweep.png
python experiments/weight_sweep.py

# 4e. Naive-fitness ablation of F-GA: F-GA with the naive fitness, release_week, 30 seeds
#     (about 5 minutes) -> results/feasible_ablation/
python experiments/run_experiments.py --methods ga_feasible_naive --instances release_week --out results/feasible_ablation

# 5. Statistics and figures for step 3 (P-GA, FRS, RS): Mann-Whitney U, A12, convergence plots,
#    comparison table
python experiments/analyze.py

# 6. Landscape analysis (plateaus, cost vs coverage) and ablation table, from steps 3 and 4 (P-GA)
#    The F-GA version used in the final report is in step 8.
python experiments/analyze_landscape.py

# 7. Instance-level analysis of P-GA (where shortfall remains, small budgets)
#    The F-GA version used in the final report is in step 8.
python experiments/analyze_instances.py

# 8. Every table and figure in the final report, F-GA as the main method -> results/paper/
#    (needs 3, 4b and 4e). Includes the F-GA landscape analysis (random swaps, improving moves,
#    cost vs coverage, ablation) and instance-level analysis (shortfall per demand level,
#    stream and day; small budgets; convergence speed), with P-GA alongside.
python experiments/analyze_paper.py
```

Steps 5 to 8 only read the files written by steps 3 and 4, so the statistics can be recomputed
from the committed raw results without rerunning any search.

**Resuming and rerunning.** `run_experiments.py` saves each finished run to its own file in
`results/runs/` (`results/ablation/runs/` for the ablation) and skips runs whose file already
exists. If it is stopped, start it again. Those per-run files are not committed (see
`.gitignore`), so in a fresh clone every run is executed. To force a full rerun in an existing
checkout, delete `results/runs/` (or `results/ablation/runs/`) first. After every invocation the
combined CSVs below are rebuilt from the per-run files.

Quick check with a smaller budget (writes to a separate folder, about 15 seconds):

```bash
python experiments/run_experiments.py --budget 10000 --seeds 5 --out results/quick
python experiments/analyze.py --results results/quick
```

## Outputs: logs, raw results and charts

**Raw results of every independent run** (committed):

| File | Content |
| --- | --- |
| `results/final_metrics.csv` | one row per run (instance, method, seed): budget, evaluations used, run time in seconds, mean fitness of all schedules scored, and the best schedule's `f`, `C`, `K`, `O`, violations, unfilled slots, share of slots meeting the required skill, peak shortfall |
| `results/checkpoints.csv` | best-so-far fitness of every run after every 100 evaluations (convergence data) |
| `results/best_schedules.npz` | the best schedule of every run, key `instance/method/seed` |
| `results/ablation/final_metrics.csv`, `checkpoints.csv`, `best_schedules.npz` | the same for the naive-fitness ablation |
| `results/feasible_ga/final_metrics.csv`, `checkpoints.csv`, `best_schedules.npz` | the same for the GA with feasibility-preserving operators |
| `results/baselines.csv` | greedy and exact baselines next to the mean of both GAs: metrics, time, gap to the optimum |
| `results/weight_sweep.csv`, `weight_sweep_summary.csv` | weight sweep: every run, and the mean per instance, split and method |
| `results/feasible_ablation/` | the naive-fitness ablation of the GA with feasibility-preserving operators |
| `results/paper/` | every table and figure in the final report (from `experiments/analyze_paper.py`) |
| `results/pilot.csv` | tuning pilot runs |
| `results/feasible_pilot.csv`, `feasible_pilot_stats.csv` | tuning of the feasibility-preserving GA: every run, and the mean per configuration |
| `results/tuning_sweep.csv`, `tuning_sweep_stats.csv` (P-GA); `results/feasible_tuning_sweep.csv`, `feasible_tuning_sweep_stats.csv` (F-GA) | population and crossover sweep: every run, and per value the test against the frozen value |
| `results/run_log.txt`, `results/ablation/run_log.txt` | console log of the experiment runner: one line per run with its final fitness and time |

**Statistics and summaries:**

| File | Content |
| --- | --- |
| `results/stats.csv` | Mann-Whitney U, p-value (raw and Bonferroni), Vargha-Delaney A12 for every pair of methods per instance |
| `results/comparison_table.csv` | per instance and method: fitness mean, std, median, min and max, mean of every metric, mean run time |
| `results/overtake.csv` | per instance: when the GA gets ahead of the feasible baseline for good |
| `results/analysis_summary.md` | the tables above in markdown |
| `results/landscape_summary.md`, `landscape_plateau.csv`, `cost_coverage.csv`, `ablation_table.csv` | landscape analysis and ablation |
| `results/instance_analysis.md`, `shortfall_slots.csv`, `shortfall_by_demand.csv`, `small_budget.csv` | instance-level analysis |

The `.md` files in `results/` hold numbers and definitions only, so they stay correct after
any rerun. **Interpretation** is written by hand in `reports/`, separately for each analysis.
These files describe the earlier P-GA results; the final report replaces them.

| File | Interprets |
| --- | --- |
| `reports/comparison_interpretation.md` | GA vs baselines, convergence, small budgets, run time |
| `reports/landscape_interpretation.md` | plateaus, local optima, cost vs coverage, naive-fitness ablation |
| `reports/instance_interpretation.md` | where and why the GA leaves shortfall on each instance |

Each report starts with a **Source** block: the default configuration and the result files it was
written from. The reports are not regenerated, so after a rerun with other settings, check their
claims against the new tables.

**Charts in the final report** (PNG files in `results/paper/`, plus `results/weight_sweep.png`):

| File | Shows |
| --- | --- |
| `paper/convergence_ordinary_week.png`, `paper/convergence_release_week.png` | convergence of all four equal-budget methods, with greedy and the optimum |
| `paper/final_fitness.png` | final fitness of every F-GA and P-GA run, with greedy and the optimum |
| `paper/shortfall.png` | share of slots left short, by demand level |
| `weight_sweep.png` | the coverage-cost trade-off and the gap to the optimum, per weight split |

**Earlier charts** (PNG files in `results/`). These were made before F-GA existed: "GA" means P-GA.
Two of them share a file name with a chart in `results/paper/`, so do not mix them up.

| File | Shows |
| --- | --- |
| `convergence_ordinary_week.png`, `convergence_release_week.png` | mean best-so-far fitness with a +/- 1 std band: P-GA, FRS and RS |
| `final_fitness.png` | final best fitness of every run, GA vs feasible random search |
| `cost_vs_coverage.png` | wage cost against coverage of the final schedules |
| `ablation.png` | GA with the real fitness vs GA with the naive fitness |
| `shortfall_by_demand.png` | share of slots left short, by demand level |
| `demo/demo_release_week_seed1.png` | convergence of the saved demo run |

The `.md` and `.csv` files open in any editor or spreadsheet program; the `.png` files in any
image viewer.

## Repository layout

```
data/generate_instances.py   instance generator (all parameters in one config block)
data/instances/*.npz         the two problem instances
src/instance.py              load_instance(path) -> Instance
src/fitness.py               evaluate / evaluate_batch: the fitness function and metrics
src/ga.py                    GA (pymoo): problem wrapper, swap + reassign mutation, run_ga
src/random_search.py         uniform and feasibility-aware random search baselines
src/greedy.py                greedy baseline: best allowed employee, slot by slot
src/exact.py                 exact baseline: proven optimum by integer programming (scipy)
src/run_result.py            shared result type, checkpoints, equal-budget check
src/naive_fitness.py         naive fitness for the ablation
src/feasible_ga.py           GA with feasibility-preserving swap, reassign and crossover
src/landscape.py             swap-neighborhood sampling for the plateau analysis
experiments/                 pilot, experiment runner and analysis scripts (see above)
tests/                       pytest tests for every module
demo.py                      live demo
results/                     raw results, statistics and figures (generated)
reports/                     hand-written interpretation of the earlier P-GA results
DECISIONS.md                 every deviation from the plan and every tuned value, with reasons
project_abstract.md          the project proposal
CS_3943_SBSE_Final_Report.pdf  the final report (ACM format)
Project-Slide-Deck.pdf       the presentation slides
```

The search algorithms (`src/ga.py`, `src/feasible_ga.py`, `src/random_search.py`) do not compute fitness themselves:
they call `evaluate_batch` from `src/fitness.py`, the same function for every method.
