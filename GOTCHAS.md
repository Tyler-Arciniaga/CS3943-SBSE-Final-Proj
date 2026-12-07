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
