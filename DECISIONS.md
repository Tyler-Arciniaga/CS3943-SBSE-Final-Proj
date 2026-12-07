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
