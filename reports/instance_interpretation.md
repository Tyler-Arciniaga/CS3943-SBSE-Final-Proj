# Interpretation: why the search succeeds or stalls on each instance (S8)

> **Superseded by the final report.** This file was written before F-GA, greedy and the optimum
> existed; "GA" here means P-GA. Correction: most of the remaining shortfall is **search error**, not a limit of the team or the fitness.
> The proven optimum leaves only slot 107 short, and covers every incident slot with the same team.

Written by hand. The numbers come from `results/instance_analysis.md`,
`results/shortfall_by_demand.csv`, `results/small_budget.csv` and
`results/landscape_plateau.csv`.

> **Source.** Default configuration, results as committed:
> budget B = 100,000 evaluations per run; GA population 50, 1 swap per child, reassign
> probability 0.1, crossover probability 0.9; fitness weights 0.6 / 0.3 / 0.1, lambda = 3,
> penalty M = 2, overtime threshold 40 h; instances generated with seed 2 (wages $45 / $65 /
> $85 for junior / mid / senior); seeds 0-29. The tables in `results/` are rebuilt by the
> scripts. **This file is not.** If any setting above changes, rerun the scripts and check
> every claim below again.

The GA beats both baselines on every run of both instances (`comparison_interpretation.md`).
"Failure" here therefore means partial: what the GA leaves unmet, and when it loses.

## Key idea: the exchange rate of the fitness

f = 0.6 · C_norm - 0.3 · K_norm - ..., so one coverage point weighs as much as a fixed number
of wage dollars: $7.56 on `ordinary_week` and $6.77 on `release_week`. One shortfall point at
demand d costs lambda · d = 3d coverage points, so it is worth:

| Demand | `ordinary_week` | `release_week` |
| --- | --- | --- |
| d = 1 | $22.7 | $20.3 |
| d = 2 | $45.4 | $40.6 |
| d = 3 | (none) | $60.9 |

A mid costs $20 an hour more than a junior, and a senior $40 more. Most of the results below
follow from comparing these numbers.

## Comparing the two instances

- **Release week leaves more shortfall overall, but almost none at the peak.** It leaves 20.4
  short slots per run vs 16.3 on the ordinary week (C 57 vs 82), but only 0.03 shortfall points
  per run at d = 3. Friday, the release day, has 0.07 shortfall points per run vs 0.97 on the
  ordinary week. The demand weighting moves the shortfall away from the deadline, as designed.
- **Likely cause of the extra shortfall: normalization (hypothesis, not tested separately).**
  The release week's C_worst includes d, so its coverage range is larger and one coverage point
  is worth less: $6.77 vs $7.56. A d = 1 shortfall point is then worth $20.3 instead of $22.7,
  right at the $20 junior-to-mid step. Upgrades that pay off on the ordinary week barely pay
  off on the release week, so the GA leaves more d = 1 slots to juniors.

## Where the GA leaves shortfall (both instances)

- **Shortfall stays where demand is low.** Share of slots left short: 5.6% at d = 1 vs 0.1% at
  d = 2 on the ordinary week; 7.6% / 0.3% / 0.1% at d = 1 / 2 / 3 on the release week
  (`shortfall_by_demand.png`). A d = 1 shortfall point is worth about $20-23, less than a
  senior's $40 premium. The fitness itself says these slots are not worth fixing with a senior,
  and the GA follows it.
- **One concrete slot: 107 (Wednesday, hour 2, QA, r = 4, d = 1).** It is short in 30 of 30
  runs on both instances. Only #3 (senior, $85) can meet r = 4 that day, and the GA always puts
  a junior there (#17 or #19). Putting #3 there in the best run changes f by -0.00018
  (ordinary) and -0.00021 (release). The GA is right not to make this move: one shortfall point
  is not worth $40 an hour.
- **Skill scarcity in incident response.** Only 4 employees have incident skill >= 4, and
  incident is the stream with the most shortfall (7.5 of 17.8 points per run on the ordinary
  week, 10.7 of 23.2 on the release week). On Monday, 11 incident slots need r >= 4 and only #2
  (senior) is available. Monday has the most incident shortfall of any day (2.9 and 4.3 points
  per run). With a single
  capable person that day, every Monday incident hour at full skill needs the same $85
  senior, so this shortfall comes from the team's makeup more than from the search.
- **Cheap people first, up to the overtime line.** Juniors work about 25 h per person on
  average, mids 19 h, seniors 5-6 h. #9 (mid, incident skill 4) has exactly 40 h in 27 of 30
  (ordinary) and 26 of 30 (release) runs, and no one in any run goes above 40 h. Overtime O is
  0 because the GA stops right at the threshold, not because overtime never matters: the
  overtime term is binding.

## Search limits

- **Local optimum for single swaps.** From the GA's final schedules, 0 of 10,000 random swaps
  improve f (`landscape_plateau.csv`). The fixes discussed above (putting #3 into slot 107) are
  reassignments, which only the rare reassign mutation and crossover can make.
- **Different seeds end at different trade-offs.** On the release week, f ranges from 0.3506
  (seed 26: C = 11, K = $19,270, 2 unfilled) to 0.3528 (seed 7: C = 81, K = $19,535, 1
  unfilled). Coverage differs a lot while f barely does: the runs sit at different points of
  the cost-coverage trade-off (`cost_vs_coverage.png`).

## Where the search fails outright: small budgets

The GA loses to the feasible random baseline if it is stopped before about 4,500-7,000
evaluations (`small_budget.csv`, `overtake.csv`). It starts from uniform random schedules,
which carry about 110 violations (about 90 day-off assignments and 20 double-bookings) at 2
fitness points each. The first few thousand evaluations go into removing them: at 4,000
evaluations, 4 of 30 runs are still invalid and the GA is behind in 30 of 30. The feasible
baseline starts valid, but it cannot learn. A natural improvement is to start the GA from
feasible schedules (seeded initial population). This was not done, so that the GA and the
uniform baseline sample the same space, as the protocol requires.
