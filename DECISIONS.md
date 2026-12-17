# Decisions and deviations

Log of every deviation from `PROJECT_CONTEXT.md` (what, why, effect) and of tuned values.

## Flat wage per seniority level (2026-12-07)

- What: junior $45, mid $65, senior $85, replacing a random wage within a band per level
  (spec 3.1, abstract "Experimental Setup"). Why: owner's choice, for simplicity. Effect:
  wage still rises with skill, so cost and coverage still conflict. Employees at the same
  level now cost the same, and `max_wage` in `K_norm` is 85.

## S1 generator choices not fixed by the spec (2026-12-07)

- Seed 2 for both instances. Effect: `ordinary_week` and `release_week` have the same team and
  the same `r`; they differ only in demand `d`, so result differences come from demand alone.
- Day 0 is Monday, so Thursday = 3 and Friday = 4. "Friday hours 4 to 9" is inclusive.
- Optional stress variants `lean_team` and `skill_scarce` are not generated yet.
- How the seed was chosen: seed 42 (the first try) left 15 hours that no schedule could staff at
  the required skill. Rule for replacing it: take the first seed from 0 upward where, in every
  hour, 4 different available employees can meet all 4 required skills (1588 of seeds 0 to 9999
  pass). Chosen before any search was run. Effect: remaining shortfall in results is not forced by
  any single hour. It ignores weekly hours, so it does not promise zero overtime at full coverage.

## S2 fitness bounds and choices not fixed by the spec (2026-12-07)

- Bounds per instance:

  | Instance | C_worst | C_best | K_max | O_max |
  | --- | --- | --- | --- | --- |
  | `ordinary_week` | -6882 | 672 | 28560 | 100 |
  | `release_week` | -7770 | 672 | 28560 | 100 |

- `O_norm` is not clipped. It stays in [0, 1] for valid schedules but can pass 1 for invalid ones
  (the abstract says normalized to [0, 1]). Effect: only schedules that already carry a penalty.
- `O_norm = 0` when `O_max = 0`, to avoid dividing by zero. Only happens on tiny test instances.
- `evaluate` calls `evaluate_batch` with one row, so the fitness math exists in one place. Bounds
  are cached as `Instance.bounds`.

## S3 search choices not fixed by the spec (2026-12-07)

- Starting GA values (replaced by the S4 frozen values below): population 100, 3 swaps per child,
  crossover probability 0.9.
- Both methods score schedules with `evaluate_batch` (the function `evaluate` itself calls), so
  the fitness is identical and runs are fast.
- The GA's initial population counts toward the budget. The budget must be a multiple of the
  population size, otherwise `run_ga` raises, because pymoo would overshoot it.
- pymoo's duplicate elimination stays on (its default): a child identical to another schedule is
  remade before scoring, so it does not use up budget. Random search has no such step (a repeat
  among 21^336 schedules is practically impossible).
- Added `src/run_result.py` (not in the spec's layout): the result type, checkpoints and the
  equal-budget assertion shared by both methods.

## S4: reassign mutation added (2026-12-07)

- What: after the swap, each child has a 0.1 chance of one random slot being set to a random
  employee or 0 (spec 3.6 fallback). Why: a swap cannot change K, O or the number of empty slots;
  owner's decision to include it. Effect: fewer unfilled slots. **No measurable effect on fitness**
  (10 seeds, 100,000 evaluations, mean `f` without / with: release 0.35195 / 0.35190, ordinary
  0.34692 / 0.34728; the spread between seeds is about 0.0004).
- **To do:** the abstract says "crossover and swap mutation" and must also mention the reassign
  mutation.

## S4: frozen configuration (2026-12-07)

| Setting | Frozen | S3 start | Tried |
| --- | --- | --- | --- |
| Budget B (evaluations per run, both methods) | 100,000 | 20,000 | 20k, 50k, 100k, 200k |
| Population size | 50 | 100 | 20, 50, 100, 200, 400 |
| Swaps per child | 1 | 3 | 1, 3, 10 |
| Reassign probability per child | 0.1 | 0 | 0, 0.1, 0.3, 0.5, 1 |
| Crossover probability | 0.9 | 0.9 | 0.1, 0.5, 0.9, 1 |

Generations = B / population = 2,000. Changes from the spec: B is 100,000 instead of 20,000.

### Pilot notes

Pilot on `release_week`, seeds 100-102, so the experiment seeds 0-29 were never used for tuning.
Reproduce with `python experiments/pilot.py` (writes `results/pilot.csv`). Means over 3 seeds:

| Configuration | `f` | `C` | Unfilled | Slots meeting skill | Peak shortfall |
| --- | --- | --- | --- | --- | --- |
| Frozen | 0.352 | 67 | 0 | 94% | 0 |
| Frozen, B = 20,000 | 0.324 | -176 | 0.7 | 77% | 1 |
| Frozen, B = 200,000 | 0.353 | 89 | 0 | 96% | 0 |
| Frozen, no reassign | 0.352 | 59 | 1.7 | 94% | 0 |
| Frozen, 3 swaps | 0.310 | -388 | 2.7 | 68% | 2.7 |
| Frozen, 10 swaps | -3.104 | -1741 | 45 | 45% | 29 |
| S3 starting values | 0.257 | -1142 | 20 | 52% | 18 |
| Random search, B = 100,000 | -151.8 | -1384 | 21 | 47% | 30 |

- **Swaps per child mattered most.** Likely reason: every swap moves two people to other hours,
  which can make them double-booked or put them on a day off, and one violation costs 2, far more
  than any gain. More swaps per child means more children that are thrown away.
- **Budget mattered next.** At 20,000 the GA was still climbing. 200,000 adds only about 0.001.
- Population 20 to 100 and crossover 0.5 to 0.9 made little difference.
- **K:** best schedule of seed 100 went from $20,460 (generation 1) up to $20,995 (generation 200,
  while empty slots were being filled) and down to $19,700 (generation 2,000).
- **O:** 0 from the first generation to the last, so there was nothing to improve (see
  `GOTCHAS.md`).
- Only the GA was tuned: random search has no settings.

## Feasibility-aware random baseline added (2026-12-07)

- What: `run_feasible_random_search` (spec 3.7, optional). For each (day, hour) it picks 4
  different employees available that day, in random order, one per stream. Same budget, same
  `evaluate`, same seeds as the other methods. Both baselines are reported; the uniform one stays
  because the abstract promises it.
- Choice not fixed by the spec: it never leaves a slot unfilled ("pick a random employee"). Every
  day has at least 4 available people, so this is always possible (asserted).
- Effect (pilot seeds 100-109, B = 100,000, mean best `f`):

  | Instance | GA | Feasible random | Uniform random |
  | --- | --- | --- | --- |
  | `release_week` | 0.3519 | 0.2720 | -152.4 |
  | `ordinary_week` | 0.3473 | 0.2670 | -152.4 |

  The GA's worst seed beat the feasible baseline's best on both instances.

## S5 experiment runner choices not fixed by the spec (2026-12-07)

- Three methods, not two: GA, uniform random search and the feasibility-aware random baseline,
  all with seeds 0-29 and B = 100,000 on both instances (180 runs).
- Checkpoints are stored in long format (`results/checkpoints.csv`: one row per run per
  checkpoint) so `analyze.py` can group them with pandas.
- Extra output not in the spec: `results/best_schedules.npz` (best schedule of every run, key
  `instance/method/seed`), for S7 (plateau sampling around GA final bests) and S8.
- Resume works through one file per finished run in `results/runs/`, written atomically. A run
  file recorded with a different budget stops the script instead of mixing budgets.

## S6 analysis choices not fixed by the spec (2026-12-07)

- Three Mann-Whitney tests per instance, not one: GA vs uniform random, GA vs feasible random,
  feasible random vs uniform random. Why: there are three methods (S5). Effect: p-values are
  also reported Bonferroni-corrected (multiplied by 3); every test stays significant
  (p = 9.1e-11 after correction, the smallest possible with 30 vs 30 and no overlap).
- Added the Vargha-Delaney A12 effect size (standard in SBSE) next to each p-value, because a
  p-value only says a difference exists, not how large. A12 = 1.0 in all six tests: every GA run
  beat every run of both baselines.
- Convergence band = mean ± 1 std over the 30 seeds. Each convergence figure has two panels:
  full range (linear x) and a zoom on valid schedules (log x), since uniform random search sits
  about 150 below the others and would hide the GA vs feasible-baseline gap.
- `final_fitness.png` (one dot per run) shows only the GA and the feasible baseline, for the same
  reason. Uniform random numbers are in the comparison table.
- The GA-overtakes-feasible point is reported two ways: on the mean curves (6,300 evaluations on
  both instances, set by the slowest GA run to become valid) and run by run with the same seed
  (median about 6,000, range 4,500 to 7,000).

## S7 landscape and ablation choices not fixed by the spec (2026-12-08)

- Plateau sampling: 10,000 random swaps per kind of start schedule, spread over 30 starts.
  Four kinds instead of the spec's two (uniform random draws, GA final bests): feasible random
  draws and feasible random final bests were added, because uniform draws are almost all
  invalid and are not a fair "unoptimized" reference. Extra columns beyond the plateau fraction:
  improving, worsening and violation-creating swaps. Seed 0.
- Cost-versus-coverage conflict is measured with Spearman rho over each method's 30 final
  schedules, alongside the scatter.
- Naive-fitness ablation: run as an extra method `ga_naive` through the same runner
  (`--methods ga_naive --out results/ablation`), so it is resumable and uses the same seeds
  and budget. It is kept out of the main comparison and S6 outputs. `run_ga` gained a `fitness`
  argument (default: the real fitness); the final metrics always come from the real `evaluate`.
- The naive fitness ignores `d`, and the two instances differ only in `d`, so `ga_naive` solves
  the same problem on both and gives identical results per seed. Expected, not a bug.
- Ablation reported on `release_week` only (owner's plan: one block of 30 runs, decided once
  S5 and S6 were done). Effect: no information lost, by the point above; `release_week` is also
  the only instance with peak (`d = 3`) slots, where the naive fitness was expected to fail.
  Run with `--instances release_week`.
- **Result differs from the spec's stated goal.** The spec expected the naive GA to "look good
  while peak shortfall is worse". Peak shortfall is only slightly worse (release week mean 0.23
  vs 0.03; 7 of 30 naive runs leave 1 point, small effect, p = 0.025). The large effect is cost:
  the naive GA spends about $25,660 vs $19,460 (+32%) to buy surplus skill, because the naive
  coverage term rewards surplus as much as it punishes shortfall, and its narrower normalization
  range lets coverage outweigh cost. Report it this way; do not claim a large peak-shortfall effect.

## S8 instance-level analysis choices (2026-12-08)

- What: the spec asks for notes on "one instance where the GA wins by a lot and one where it is
  closest or weakest". With only two instances, and A12 = 1.0 on both, S8 instead compares
  `ordinary_week` with `release_week` and explains, per instance, where the GA leaves shortfall
  and why. Owner's choice, for simplicity and speed. "Failed" here means partial: what the GA
  leaves unmet, not a loss to the baselines.
- Uses only existing S5 outputs (no new runs): `experiments/analyze_instances.py` writes
  `results/instance_analysis.md`, `shortfall_slots.csv`, `shortfall_by_demand.csv/.png`. The
  bullet notes are generated from the data, so rerunning keeps them in sync.
- Added an "exchange rate" view of the fitness: one coverage point weighs as much as
  (0.6 / C_range) / (0.3 / K_max) dollars of wages ($7.56 ordinary, $6.77 release). It is a
  reading aid, not a change to the fitness.
- Convergence speed: evaluations until the best-so-far reaches 95% and 99% of the run's final f.
  Only defined for runs whose final f is positive (all 60 real GA runs).

## S9 live demo choices (2026-12-09)

- **Budget 8,000 instead of the spec's 4,000** (spec 3.10). Why: at 4,000 the GA is behind the
  feasible random baseline in 30 of 30 seeds on both instances, because it is still removing
  violations; it gets ahead for good between 4,500 and 7,000 evaluations
  (`instance_analysis.md`, "Where the search fails: small budgets"). At 8,000 it is ahead in
  30 of 30 seeds on both instances. Owner's decision.
- The demo also runs the feasible random baseline with the same budget and seed and prints both
  side by side, plus the full-experiment GA mean from `results/final_metrics.csv` as a reference.
  Why: at 8,000 the GA's lead comes mostly from lower cost; its coverage is still far from the
  100,000-evaluation result (seed 1 on `release_week`: C = -838 and 13 unfilled slots, against a
  full-run mean of C = 57 and 0.5 unfilled).
- `--pace` (default 0.13 s) pauses after each printed generation so the log can be followed live.
  The search itself takes about 2 s; with pauses the run takes about 25 s, as spec 3.10 asks. The
  printed search time excludes the pauses. `--pace 0` turns them off.
- Fallback output: `results/demo/demo_release_week_seed1.txt` and `.png`, from
  `python demo.py` (defaults: `release_week`, seed 1, budget 8,000).

## Generated summaries hold numbers only (2026-12-12)

- What: `analyze.py` and `analyze_instances.py` no longer write interpretation into
  `results/*.md`. Every sentence that stated a conclusion is now a table of numbers;
  definitions (what a column means) stay. The interpretation moved to three hand-written
  files in `reports/`, each opening with a Source block listing the default configuration and
  the result files it relies on. Why: the generated prose filled in numbers but its conclusions
  were fixed text, so a rerun with other settings could produce a file that contradicts itself.
  Effect: no result changes (all CSVs and figures regenerate identical). New output
  `results/overtake.csv` (when the GA gets ahead of the feasible baseline, previously only in
  prose).
- `analyze_instances.py` now reads the wage per level from `data/generate_instances.py`
  (`LEVELS`) instead of its own hardcoded copy, so changing the generator's wages cannot break it.

## Population and crossover sweep (2026-12-12)

- What: `experiments/tuning_sweep.py` runs population 20, 50, 100, 200, 400 and crossover
  probability 0.1, 0.5, 0.9, 1.0 on `release_week`, 10 pilot seeds each (100-109), full budget,
  other settings frozen. Each value is compared with the frozen one (Mann-Whitney U, A12).
  Why: the S4 table above lists values as "tried" that have no recorded runs in
  `results/pilot.csv` (population 200 and 400, crossover 0.1 and 1, budget 50,000, reassign 0.3
  and 1), and 3 seeds could not separate the remaining population and crossover values. The
  report needs tuning backed by data (rubric 2.3).
- Result (`results/tuning_sweep_stats.csv`): the frozen values are confirmed. Population 50 and
  crossover 0.9 have the highest mean f (0.3519). Population 20 (p = 0.076) and crossover 1.0
  (p = 0.34) are not significantly different; population 100, 200, 400 and crossover 0.1, 0.5 are
  significantly worse (p <= 0.0046, still significant after Bonferroni for 7 tests). Larger
  populations lose because the fixed budget leaves fewer generations (250 at population 400).
- Effect: no change to the frozen configuration or to any experiment result. The report lists as
  "tried" only values with recorded runs: budget 20k / 100k / 200k and reassign 0 / 0.1 / 0.5
  (pilot), population and crossover (sweep). Budget 50,000 and reassign 0.3 and 1 are no longer
  claimed.

## Feasibility-preserving operators (2026-12-16)

- What: a second GA, `run_ga_feasible` in `src/feasible_ga.py`, whose operators never add a
  violation. Owner's decision. It changes the DECIDED operators of spec 3.6, so it sits next to the
  original GA; the original GA and all its results are unchanged.
  - Swap: only if both people are available and not double-booked in their new slots. Random pairs
    are drawn until one is allowed (at most 100 tries).
  - Reassign: only to someone available that day and free that hour, or to empty.
  - Crossover: each child takes whole hours (4 streams) from one parent or the other. Both hard
    rules can be checked inside one hour, so a valid hour stays valid.
- Why: demo feedback. Most mutated children of a valid schedule broke a rule and were wasted.
- The initial population stays uniform random. Why: same starting distribution as the original GA
  and the uniform random baseline, so a difference between the two GAs comes from the operators
  alone. So schedules can still be invalid early in a run; the penalty removes those violations.
  The claim is "valid parents always have valid children", not "every schedule is valid".
- Checking whether a move is allowed is not counted as an evaluation, because the schedule is not
  scored. The budget (100,000 scored schedules) is the same, but a run takes longer.
- `run_ga` gained `crossover` and `mutation` arguments (default: the original operators). Checked:
  seed 0 on both instances gives exactly the saved S5 schedules.

### Tuning (`experiments/feasible_pilot.py`, `results/feasible_pilot_stats.csv`)

- `release_week`, pilot seeds 100-109, full budget, every combination of swaps 1, 2, 3, 5 and
  reassign probability 0.1, 0.5, 1. Rule fixed before the runs: highest mean `f` wins. Population 50
  and crossover 0.9 were kept, not retuned for the new operators.
- **Frozen: 1 swap, reassign probability 1.0.** With 1 swap the three reassign values are practically
  tied (mean `f` 0.35337, 0.35334, 0.35334). More swaps per child are worse, even though they no
  longer create violations.

  | Configuration (10 seeds) | mean `f` | worst `f` | Valid children | First valid schedule |
  | --- | --- | --- | --- | --- |
  | Feasible GA, frozen | 0.35337 | 0.35325 | 98% | 1,944 evaluations |
  | Original GA | 0.35190 | 0.35088 | 22% | 3,347 evaluations |

  "Valid children" = share of schedules scored after the initial population that break no rule.
- These are tuning runs, not the result to report. That is the experiment below.
- **To do:** the abstract and the report must describe these operators if this GA is reported.

### Experiment (2026-12-16)

- Run once with the frozen settings: seeds 0-29, both instances, B = 100,000 (60 runs).
  `python experiments/run_experiments.py --methods ga_feasible --out results/feasible_ga`.
  Kept apart from the main results; `analyze.py` does not include it yet.

  | Instance | GA | mean `f` | std | worst | best | Slots meeting skill | Seconds per run |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | `ordinary_week` | Feasible | 0.34859 | 0.00013 | 0.34821 | 0.34885 | 98.2% | 8.8 |
  | `ordinary_week` | Original | 0.34716 | 0.00041 | 0.34623 | 0.34791 | 95.1% | 5.1 |
  | `release_week` | Feasible | 0.35327 | 0.00018 | 0.35274 | 0.35354 | 96.3% | 8.8 |
  | `release_week` | Original | 0.35190 | 0.00057 | 0.35060 | 0.35280 | 93.9% | 5.0 |

- Feasible vs original, two-sided Mann-Whitney on the 30 final `f`: ordinary p = 3.0e-11,
  A12 = 1.0; release p = 3.3e-11, A12 = 0.999. (Not yet corrected for the other tests.)
- Every final schedule of both GAs is valid and has no overtime.

## Greedy and exact baselines (2026-12-16)

- What: two baselines beyond the spec. `src/greedy.py` fills each slot with the allowed employee who
  adds the most to `f`, hardest slots (`d * r`) first, and never revisits a choice. `src/exact.py`
  writes the problem as an integer program and solves it with HiGHS (`scipy.optimize.milp`) until
  the optimum is proven (gap 0). Why: demo feedback asked for a greedy or integer programming
  baseline. Random search shows that the GA beats chance; greedy shows whether it beats a simple
  rule, and the optimum shows how far it is from the best possible. Owner's decision.
- Outside the equal-budget rule (spec 3.7): neither method works by scoring many schedules, and
  neither is random. So each has one result per instance, compared on `f` and time, and there is no
  Mann-Whitney test; instead we count the GA runs that beat greedy. The equal-budget comparison with
  random search is unchanged.
- Greedy order: hardest first and time order were both tried. Hardest first is better on both
  instances, so it is the one to report (the stronger opponent). Both are in the results.
- An integer program works here because `f` is linear once skills and requirements are known: coverage
  and cost are sums over slots, and overtime needs one extra variable per employee.
- Result (`results/baselines.csv`; GA rows are the mean of 30 runs):

  | Method | ordinary `f` | gap | release `f` | gap | Time | Runs beating greedy |
  | --- | --- | --- | --- | --- | --- | --- |
  | Exact (optimum) | 0.34907 | 0 | 0.35363 | 0 | 0.1 s | n/a |
  | Feasible GA | 0.34859 | 0.14% | 0.35327 | 0.10% | 8.8 s | 30 and 30 of 30 |
  | Greedy, hardest first | 0.34791 | 0.33% | 0.35250 | 0.32% | 0.01 s | n/a |
  | Greedy, time order | 0.34745 | 0.46% | 0.35189 | 0.49% | 0.01 s | n/a |
  | Original GA | 0.34716 | 0.55% | 0.35190 | 0.49% | 5.1 s | 0 and 5 of 30 |

- **Report honestly:** the exact solver is better and far faster than either GA on these instances.
  Also, the feasible GA beats greedy on `f` but not on every metric: greedy meets the required skill in
  99.7% of slots (feasible GA 98.2% ordinary, 96.3% release). On release week the GA has lower coverage
  (C 93 vs 116) and wins on `f` through lower wages ($19,572 vs $19,800).

## Weight sweep (2026-12-16)

- What: `experiments/weight_sweep.py` keeps the overtime weight at 0.1 and splits the other 0.9
  between coverage and cost in 7 ways (0.2 / 0.7 to 0.8 / 0.1). Per split and instance: the exact
  optimum, greedy, and the feasible GA with its frozen settings and seeds 0-9. Why: demo feedback. One
  set of weights shows only one point of the coverage-cost trade-off, and Spearman rho over 30 final
  schedules does not show the trade-off itself. Owner's decision.
- **The weights stay 0.6 / 0.3 / 0.1.** This measures sensitivity; it is not tuning. Every split is
  reported.
- `evaluate`, `evaluate_batch`, `run_greedy` and `solve_exact` gained a `weights` argument (default: the
  project's weights). Checked: the 0.6 / 0.3 rows equal the saved experiment runs for seeds 0-9.
- `f` is compared only within a split, as a plain difference to the optimum (`gap`). Across splits each
  `f` is a different formula, so C, K and unfilled slots are compared. Percent gaps are not used: at
  cost-heavy splits the best `f` is almost 0.
- Result (`results/weight_sweep_summary.csv`, `weight_sweep.png`), optimum per split:

  | Coverage / cost | ordinary C | K | unfilled | release C | K | unfilled |
  | --- | --- | --- | --- | --- | --- | --- |
  | 0.2 / 0.7 | -6756 | $135 | 333 | -7149 | $495 | 325 |
  | 0.3 / 0.6 | -5518 | $1,965 | 295 | -5356 | $2,780 | 280 |
  | 0.4 / 0.5 | -1919 | $11,240 | 96 | -2869 | $8,575 | 157 |
  | 0.5 / 0.4 | -412 | $16,670 | 14 | -434 | $16,615 | 13 |
  | **0.6 / 0.3** | 126 | $19,760 | 0 | 126 | $19,760 | 0 |
  | 0.7 / 0.2 | 176 | $20,260 | 0 | 176 | $20,260 | 0 |
  | 0.8 / 0.1 | 524 | $25,620 | 0 | 524 | $25,620 | 0 |

- Of the tested splits, ours is the most cost-focused one whose optimum staffs every slot. Below it, the
  fitness prefers leaving slots empty. Going to 0.8 / 0.1 costs about $5,900 more.
- The GA's mean gap to the optimum is at most 0.0013 in `f` at every split. It beats greedy on average
  from 0.4 / 0.5 upward (7 to 10 of 10 runs). **At 0.2 / 0.7 and 0.3 / 0.6 greedy is as good or better**
  (the GA beats it in 0 of 10 runs).
- Overtime is 0 in every schedule at every split.
- Limit: a weighted sum can only find trade-offs on the convex outline of the Pareto front, even with an
  exact solver. NSGA-II would search for the rest (future work).

## Report analysis with the feasible GA (2026-12-17)

- The report uses the feasibility-preserving GA (called F-GA there) as the main method and the original GA
  (P-GA) as a comparison. `experiments/analyze_paper.py` writes every table and figure for it to
  `results/paper/`. The older analysis scripts and their outputs still describe the original GA.
- New runs: naive-fitness ablation with F-GA (`ga_feasible_naive`, `release_week`, seeds 0-29), so the
  ablation uses the main method.
- Four random methods now give 6 pairs per instance, so Bonferroni multiplies by 6 (was 3).
- **Correction.** `reports/` and the earlier draft say the shortfall the GA leaves comes from the fitness
  trade-offs and the team, and that its final schedules are local optima for swaps. The optimum shows that
  only slot 107 is a trade-off: it leaves 1 slot short, P-GA 16.3 / 20.4 and F-GA 6.2 / 12.3
  (ordinary / release). Trying every single swap and reassign shows that no final schedule of either GA
  is a strict local optimum.

## Population and crossover sweep for F-GA (2026-12-17)

- What: `experiments/tuning_sweep.py --ga ga_feasible` repeats the 2026-12-12 sweep with F-GA: same values,
  `release_week`, seeds 100-109, full budget, other settings frozen. Why: F-GA is the main method, but it
  took population 50 and crossover 0.9 from P-GA without a check of its own. Owner's decision.
- Run after the main experiment, as a check. It could not influence the reported runs, and nothing was
  changed because of it.
- Result (`results/feasible_tuning_sweep_stats.csv`): both values hold. They have the highest mean `f`
  (0.35337). Population 20 (p = 1.0), population 100 (p = 0.037, but 0.26 after Bonferroni for 7 tests) and
  crossover 1.0 (p = 0.73) are not significantly different. Population 200 and 400 and crossover 0.1 and 0.5
  are significantly worse (p = 0.0002, 0.0013 after Bonferroni).
- Effect: no change to the frozen configuration or to any experiment result. The note above that population
  and crossover were "kept, not retuned" for F-GA still describes how they were chosen.
