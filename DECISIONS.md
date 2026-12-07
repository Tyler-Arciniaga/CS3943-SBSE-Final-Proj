# Decisions and deviations

Log of every deviation from `PROJECT_CONTEXT.md` (what, why, effect) and of tuned values.

## Flat wage per seniority level (2026-12-07)

- What: junior $45, mid $65, senior $85, replacing a random wage within a band per level
  (spec 3.1, abstract "Experimental Setup"). Why: owner's choice, for simplicity. Effect:
  wage still rises with skill, so cost and coverage still conflict. Employees at the same
  level now cost the same, and `max_wage` in `K_norm` is 85.
