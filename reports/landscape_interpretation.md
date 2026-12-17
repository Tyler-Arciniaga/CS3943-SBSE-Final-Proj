# Interpretation: landscape and naive-fitness ablation

> **Superseded by the final report.** This file was written before F-GA, greedy and the optimum
> existed; "GA" here means P-GA. Correction: the final schedules are **not** strict local optima: checking every single swap and
> reassign finds at least one improving move in all of them.

Written by hand. The numbers come from `results/landscape_summary.md`,
`results/landscape_plateau.csv`, `results/cost_coverage.csv` and `results/ablation_table.csv`.

> **Source.** Default configuration, results as committed:
> budget B = 100,000 evaluations per run; GA population 50, 1 swap per child, reassign
> probability 0.1, crossover probability 0.9; fitness weights 0.6 / 0.3 / 0.1, lambda = 3,
> penalty M = 2; instances generated with seed 2; seeds 0-29; landscape sampling with seed 0,
> 10,000 random swaps per kind of start schedule over 30 start schedules. The ablation was run
> on `release_week` only. The tables in `results/` are rebuilt by the scripts. **This file is
> not.** If any setting above changes, rerun the scripts and check every claim below again.

## Plateaus and local optima (`landscape_plateau.csv`)

- **Plateaus exist but are not the main obstacle.** 11-14% of random swaps leave f unchanged,
  whatever the start schedule. A third (random draws) to four fifths (GA final bests) of those swaps exchange two slots that
  hold the same employee (`no_op`), which changes nothing. Only about 2-9% of swaps are truly
  neutral moves.
- **The GA's final schedules are local optima for single swaps.** From them, 0.0% of 10,000
  swaps improve f, 89% make it worse and 76% create a violation. The mean loss of a worsening
  swap is 2.44, about one violation. From random valid schedules, 10% of swaps still improve f.
- **Why swaps mostly hurt.** A swap moves two people into different hours. In a good schedule,
  that usually puts someone on a day off or in an hour where they already work. This is also
  why 1 swap per child was the best setting in tuning: 3 and 10 swaps produced mostly invalid
  children (`DECISIONS.md`, "Pilot: frozen configuration").
- **A swap cannot change cost or overtime.** It keeps each person's hour count, so K, O and the
  number of empty slots move only through crossover and the reassign mutation. That is why the
  reassign mutation was added, and why the remaining improvements in the GA's final schedules
  are reassignments, not swaps (`instance_interpretation.md`).
- **Same-ID swaps are more common in the GA's schedules** (8.7% vs 4.7%). Likely reason: the GA
  concentrates hours on fewer, cheaper people (juniors average about 25 h, seniors about 6 h), so
  two random slots more often hold the same person.

## Cost and coverage conflict (`cost_coverage.csv`, `cost_vs_coverage.png`)

- **More coverage costs more.** Over the GA's 30 final schedules per instance, wage cost K and
  coverage C have Spearman rho = 0.97 (`ordinary_week`) and 0.95 (`release_week`), with
  p < 1e-15. Runs that bought more coverage paid more for it.
- **The GA's runs end at different points of the trade-off.** On `ordinary_week`, the lowest-f run has
  C = 40 and K = $19,380, and the highest-f run has C = 114 and K = $19,780, yet their f differs
  only by 0.0017 (0.3462 vs 0.3479, `instance_analysis.md`). The weighted fitness treats these as almost equally good.
  This is a sign that the objectives conflict and that a multi-objective algorithm (for example
  NSGA-II) could return the whole trade-off front instead of one point.

## Naive-fitness ablation (`ablation_table.csv`, `ablation.png`)

The same GA was run with a naive coverage term: `sum(s_i - r_i)`, with no asymmetry and no
demand weighting. The final schedules were then judged on the real metrics.

- **The naive GA buys coverage with money.** It reaches much higher coverage (C 492 vs 57) and
  meets the required skill in more slots (97.8% vs 93.9%), but spends 32% more on wages
  ($25,660 vs $19,460). A12 is 1.0 for cost in favor of our fitness and 0.0 for coverage in
  favor of the naive one.
- **Why.** The naive term rewards a surplus skill point as much as it punishes a missing one,
  so putting a senior where a junior would do always looks worth paying for. Its narrower
  normalization range also lets coverage outweigh cost. Our asymmetric, demand-weighted term
  only rewards spending where shortfall is expensive.
- **Peak shortfall: only a small effect.** The naive GA leaves 0.23 shortfall points per run at
  the release peak vs 0.03 for ours (7 of 30 naive runs miss one point; p = 0.025,
  A12 = 0.60, small). The plan expected a large peak-shortfall effect. The data does not show
  one, so the main effect of the fitness design is cost, not peak protection.
- **Why only `release_week`.** The naive fitness ignores demand d, and d is the only difference
  between the instances. The naive GA therefore gives identical results on both, per seed.
