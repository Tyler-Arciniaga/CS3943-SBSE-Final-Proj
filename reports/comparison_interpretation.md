# Interpretation: GA against the baselines

> **Superseded by the final report.** This file was written before F-GA, greedy and the optimum
> existed; "GA" here means P-GA. Correction: it covers only P-GA, FRS and RS, with Bonferroni x 3. The report has four methods (x 6),
> plus greedy and the optimum.

Written by hand. The numbers come from `results/analysis_summary.md`, `results/stats.csv`,
`results/comparison_table.csv`, `results/overtake.csv` and `results/small_budget.csv`.

> **Source.** Default configuration, results as committed:
> budget B = 100,000 evaluations per run for every method; GA population 50, 1 swap per
> child, reassign probability 0.1, crossover probability 0.9; fitness weights 0.6 / 0.3 / 0.1,
> lambda = 3, penalty M = 2; instances generated with seed 2; seeds 0-29 (30 runs per method
> per instance). The tables in `results/` are rebuilt by the scripts. **This file is not.** If
> any setting above changes, rerun the scripts and check every claim below again.

## The GA beats both baselines on every run

- **Every GA run beat every run of both baselines.** All six Mann-Whitney tests have
  A12 = 1.000 and p = 9.06e-11 after Bonferroni correction (`stats.csv`). This is the smallest
  p-value possible with 30 against 30 runs and no overlap at all. The GA's worst run scored
  higher than the feasible baseline's best run on both instances: 0.3462 vs 0.2705 on
  `ordinary_week`, 0.3506 vs 0.2749 on `release_week` (`comparison_table.csv`).
- **Uniform random search never finds a valid schedule.** Its best schedules still have about
  14 double-bookings and 62 day-off assignments. At 2 fitness points each, that gives
  f ≈ -151. The penalty decides its fitness, not coverage or cost. The reason is the size of
  the space (21^336) compared with the valid part of it: a uniform draw is invalid almost
  always.
- **The feasible baseline is the fair comparison.** It only draws valid schedules, so the
  difference to the GA comes from search, not from avoiding violations. Its schedules are valid
  but poorly matched. Only 56% of slots meet the required skill (GA: 94-95%), C is -654 and
  -760 (GA: +82 and +57), and on `release_week` it leaves 12.8 shortfall points at the release
  peak (GA: 0.03). It also costs more: $21,600 vs $19,500.
- **The GA's runs are very consistent.** The standard deviation of the final f is 0.0004 to
  0.0006. The seed changes which schedule the GA finds, not how good it is.

## Convergence (`convergence_<instance>.png`, `overtake.csv`)

- **The GA first removes violations, then improves.** It starts from uniform random
  schedules, so its first few thousand evaluations go into removing rule violations. The
  median run has a valid schedule after 3,300 evaluations, the slowest after 6,300
  (`instance_analysis.md`). Run by run, the GA overtakes the feasible baseline for good after
  4,500 to 7,000 evaluations (median about 6,000).
- **The mean curve crosses later than the median run.** The mean GA curve passes the feasible
  baseline at 6,300 evaluations on both instances. That is set by the slowest run: the mean
  only enters the valid range once *every* run has a valid schedule, since each leftover
  violation costs 2. The wide GA band just before the crossing (zoom panel) comes from those
  last invalid runs.
- **The feasible baseline is flat.** Between 4,000 and 100,000 evaluations it gains only 0.003
  in mean best f, while the GA gains 0.364 (`small_budget.csv`). Sampling more valid schedules
  barely helps; building on good ones does.
- **The GA is still improving slowly at the end.** It reaches 95% of its final f after about
  28,000 evaluations and 99% after about 55,000. The median run's last improvement is at about
  97,000 to 98,500. The tuning pilot showed that doubling the budget to 200,000 adds only about
  0.001 (`DECISIONS.md`, "Pilot: frozen configuration"), so B = 100,000 is close to where returns flatten.

## Where the GA loses: small budgets

If the GA is stopped at 4,000 evaluations (the demo budget first planned), it is behind the
feasible baseline in 30 of 30 runs on both instances, and 4 of 30 runs are still invalid
(`small_budget.csv`). It is ahead in about half the runs at 6,000 and in every run from
8,000 on. That is why `demo.py` uses 8,000 (`DECISIONS.md`, "Live demo choices").

## Execution time (`final_metrics.csv`, column `seconds`)

Mean time for one run of 100,000 evaluations: GA about 5.0 s, feasible random search about
4.0 s, uniform random search about 1.1 s. All methods score schedules with the same batched numpy fitness.
Likely reasons for the difference (not profiled): the GA scores 50 schedules per call over
2,000 generations, with pymoo's per-generation overhead, while uniform random search scores
1,000 per call; the feasible sampler builds its schedules hour by hour. The full experiment (180 runs) took 10.2 minutes (`run_log.txt`).
