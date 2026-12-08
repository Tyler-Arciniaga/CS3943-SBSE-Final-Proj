# Gotchas

One-off notes and things to watch out for and remember. Deviations from the spec and tuned values
still go in `DECISIONS.md`.

## Be ready to explain in Q&A

### `O_norm` can exceed 1

- **What:** `O_norm = O / O_max`, and `O_max` (100 for both instances) assumes nobody works on a
  day off or takes two slots in the same hour. A schedule that breaks those rules can have more
  overtime than that, so `O_norm` goes above 1.
- **What to say:** the terms are normalized to [0, 1] **for valid schedules**. The abstract says
  [0, 1] without that qualifier.
- **Why it is left alone:** only schedules that already carry a penalty are affected, and the spec
  does not ask for clipping.

### An empty schedule scores `f = 0`, far above a random one

- **What:** leaving every slot unfilled gives `f = 0`. Uniform random schedules average about
  `f = -227` on both instances (10,000 samples, seed 0) because of the constraint penalty.
- **Why it matters:** "the GA beats random search" is a low bar. Beating random search does not by
  itself show that the GA found good schedules, so also look at the metrics (violations, unfilled
  slots, fraction of slots meeting required skill).
- **Possible fix:** add the optional feasibility-aware random baseline (spec 3.7) if there is time.

### What actually made the GA better (S4)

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
