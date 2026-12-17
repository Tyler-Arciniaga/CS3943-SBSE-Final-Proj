# Gotchas

One-off notes and things to watch out for and remember. Deviations from the original plan and tuned values
still go in `DECISIONS.md`.

## Be ready to explain in Q&A

### `O_norm` can exceed 1

- **What:** `O_norm = O / O_max`, and `O_max` (100 for both instances) assumes nobody works on a
  day off or takes two slots in the same hour. A schedule that breaks those rules can have more
  overtime than that, so `O_norm` goes above 1.
- **What to say:** the terms are normalized to [0, 1] **for valid schedules**. The abstract says
  [0, 1] without that qualifier.
- **Why it is left alone:** only schedules that already carry a penalty are affected, and the plan
  does not ask for clipping.

### An empty schedule scores `f = 0`, far above a random one

- **What:** leaving every slot unfilled gives `f = 0`. Uniform random schedules average about
  `f = -227` on both instances (10,000 samples, seed 0) because of the constraint penalty.
- **Why it matters:** "the GA beats random search" is a low bar. Beating random search does not by
  itself show that the GA found good schedules, so also look at the metrics (violations, unfilled
  slots, fraction of slots meeting required skill).
- **Fix (done):** the feasibility-aware random baseline. Its schedules have no violations and no
  empty slots, so it scores about 0.25 on average and 0.27 at best. The GA still wins clearly
  (0.35).

### What actually made the GA better (pilot)

- **What:** the jump from `f` = 0.26 to 0.35 on `release_week` came from 1 swap per child instead of
  3 and a 5x larger budget. The reassign mutation does not measurably change fitness.
- **What to say:** do not claim the reassign mutation caused the improvement. It leaves slightly
  fewer empty slots and is the only mutation that can change cost. Crossover can too, which is why
  swap-only runs also reach 0.35.

### Overtime never shows up in the results

- **What:** `O` = 0 in every pilot run, GA and random. 336 hours over 20 people is about 17 each,
  far below 40, so the overtime term is inactive unless a schedule leans heavily on a few people.
- **Why it matters:** the real trade-off in these results is coverage against cost. Do not present
  overtime as a conflict the GA resolved.
- **Update (instance-level analysis):** the GA's final schedules *do* lean on a few people. Employee #9 (mid, $65,
  incident skill 4) works exactly 40 h in 26-27 of 30 runs, and no run goes past 40. So `O` is 0
  because the GA stops right at the threshold: the overtime term acts as a cap. Say "overtime
  limits how much the cheapest skilled people are used", not "overtime is irrelevant".

### Remaining shortfall is a fitness trade-off, not a search failure

- Slot 107 (Wed, QA, r = 4, d = 1) is short in all 30 runs on both instances: only senior #3
  ($85) can meet it, and putting #3 there lowers f. At d = 1 a shortfall point is worth only
  about $20-23 of wages under these weights, less than the $40 senior premium.
- If asked "why doesn't the GA fix it?": the fitness says it is not worth it. Raising lambda or
  the coverage weight would change that; the search is doing what the objective asks.

### The feasible baseline leads the GA for the first ~6,000 evaluations

- **What:** on `release_week` (seeds 100-102) the feasible baseline is ahead until 5,500 to 6,400
  evaluations, then the GA overtakes it and keeps climbing; the baseline barely moves after that
  (0.268 at 2,000 evaluations, 0.272 at 100,000).
- **Why:** the GA starts from uniform random schedules full of violations and first has to remove
  them. The baseline starts valid but cannot learn.
- **Why it matters:** with a demo budget below about 6,000, the GA would lose to this baseline.
  The convergence plots will show the crossing; explain it rather than hide it.

### Landscape: what to say

- **Plateaus are modest.** About 11-14% of random swaps leave fitness unchanged, and roughly
  half of those (5-9%) are swaps of two slots holding the same person, which change nothing.
- **The GA ends at a local optimum for single swaps.** From the GA's final schedules, 0 of
  10,000 swaps improve fitness (0-1 per instance), and 89% make it worse, 76% because the swap
  creates a double-booking or a day-off assignment. Better schedules may exist, but they are
  more than one swap away. Crossover is what can still make bigger jumps.
- **Cost and coverage conflict.** Within the GA's 30 final schedules, more coverage comes with
  more cost (Spearman rho 0.95-0.97). Across methods it is different: the GA is both cheaper
  and better covered than the feasible baseline, so it is not just buying coverage.

### Naive-fitness ablation: the result is about cost, not peaks

- The naive GA leaves peak shortfall only slightly worse (see DECISIONS.md, "Landscape and ablation choices"). Its clear
  failure is cost: +32% wages for surplus skill that the business does not need.
- Its "slots meeting required skill" is higher (0.98 vs 0.94-0.95): a metric that looks better
  for the naive fitness. Be ready to explain why ours is still preferred: it meets demand where
  it matters (weighted by d) at a much lower cost, and our fitness says explicitly that surplus
  is worth less than shortfall.
