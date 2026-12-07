# SBSE Final Project: Context for Claude Code

## 0. How to use this file

- Read this whole file before doing any task. Companion file: `project_abstract.md` (the proposal abstract, which records what was promised). If this file and the abstract disagree, stop and flag it instead of choosing silently.
- Status tags: **DECIDED** = fixed by the owner, do not change. **PROPOSED** = sensible default, change only if needed and log it in `DECISIONS.md`. **TUNABLE** = tune in the pilot step, then freeze before the full experiments.
- Rules for all code:
  - The owner is new to SBSE beyond theory and must explain every part of the code live during Q&A. Prefer simple, readable code over clever code, and add short comments that explain SBSE terms (fitness, plateau, elitism, convergence).
  - Deterministic: every random choice takes a seed.
  - Every module gets pytest tests. No step is done until its acceptance checks pass.
  - Never silently deviate from the spec. Log every deviation (what, why, effect) in `DECISIONS.md`.

## 1. Assignment and deadline

**Deadline: Thursday Dec 10, 2026, 11:59 PM.** The project must be implemented to give the demo.

Demo assignment: a presentation (8 to 12 slides), then a live run of the search, then questions. Present:

1. The SE task and motivation (why the search space is too large for manual effort).
2. Problem formulation: representation, fitness function (mathematical definition), search operators.
3. Fitness landscape and algorithm choice (plateaus, local optima, conflicting objectives, why the algorithm suits it).
4. Novelty versus existing SBSE approaches.
5. Live search run on a real instance from the repository, showing logs or convergence as it runs.
6. Results: convergence charts, comparison with the baseline with statistical results, and why the search succeeded or failed on specific instances.
7. Questions: every team member answers about the formulation, code and results.

| # | Criterion | What graders look for | Pts |
| --- | --- | --- | --- |
| 1.1 | Search space definition | Clear mapping of the SE problem to a searchable representation | 7 |
| 1.2 | Fitness function rigor | Defined mathematically, computable, reflects the goal | 7 |
| 1.3 | Operator design | Selection, mutation, crossover (or neighborhood moves) fit the representation | 6 |
| 1.4 | Live search run | Runs on a real instance during the demo without crashing; output shown and explained | 5 |
| 1.5 | Novelty | Extension of a known algorithm, or a distinctive SE dataset, positioned against existing work | 8 |
| 1.6 | Result analysis | Goes beyond averages: explains why search succeeded or failed on specific instances, using convergence and comparison charts | 7 |
| 1.7 | Communication | Slides explain search process and results; focus on landscape, algorithm choice, comparison; every member can answer | 10 |

Feedback on the earlier abstract (17.5/20): fitness function praised. Criticism: the comparison should be fairer, with both methods exploring the same kinds of schedules, evaluating the same number of candidates per run, and reporting the best result from each run. Also: explain how the example maps to staffing a software project. Sections 3.7 and 2 respond to these.

## 2. Project summary

**Task:** search-based staffing of a software team. Assign employees to hourly slots of work streams over one week so that skill coverage of demand is maximized while wage cost and overtime are minimized.

**Mapping to software work:** a slot is one hour of one work stream on one day. Work streams: 0 incident response, 1 support triage, 2 code review, 3 QA (chosen because each needs someone on duty every hour). Required skill r is the expertise a stream needs that hour. Demand multiplier d is deadline pressure (1 normal, 2 sprint end, 3 release-day peak). Overtime is crunch hours.

**Scope note (state it in the slides):** tasks are abstracted as recurring hourly work-stream coverage (capacity allocation). Task durations, effort estimates and dependencies are out of scope.

**Novelty claim:** a demand-weighted, asymmetric coverage fitness function (shortfall hurts more than surplus helps, scaled by demand), plus a measured landscape analysis and an equal-budget GA versus random search comparison. Related work to position against: software project scheduling and staffing with GAs, for example Alba and Chicano, "Software project management with GAs"; and "Dynamic Staffing and Rescheduling in Software Project Management: A Hybrid Approach" (PMC4902186). Those model task scheduling with dependencies; this project models hourly capacity coverage with demand-weighted asymmetric shortfall.

## 3. Specification

### 3.1 Instance schema (DECIDED structure, PROPOSED generator values)

Employees are numbered 1..E. ID 0 means "unfilled". N = 7 days x 12 hours x 4 streams = 336 slots.

Slot index: `i = (day * 12 + hour) * 4 + stream`, with day 0..6, hour 0..11, stream 0..3. Reshaping a schedule to `(84, 4)` gives one row per (day, hour).

An instance file (`.npz`) holds:

| Field | Shape | Meaning |
| --- | --- | --- |
| `day`, `hour`, `stream` | (N,) | slot coordinates |
| `r` | (N,) | required skill, 1 to 5 |
| `d` | (N,) | demand multiplier, in {1,2,3} |
| `wage` | (E+1,) | hourly wage, `wage[0] = 0` |
| `skill` | (E+1, 4) | skill per stream, 1 to 5, `skill[0, :] = 0` |
| `avail` | (E+1, 7) | bool, available on that day (`avail[0, :] = True`) |
| `name`, `seed` | scalars | instance metadata |

Generator rules (PROPOSED, fixed seeds, all parameters in one config block):

- 20 employees: 6 seniors, 8 mids, 6 juniors. Wage by seniority: junior $40 to 55, mid $55 to 75, senior $75 to 90.
- Skills: each employee has 1 or 2 primary streams (senior 4 to 5, mid 3 to 4, junior 2 to 3) and weaker skill elsewhere (senior 2 to 4, mid 1 to 3, junior 1 to 2). Wage must correlate with skill so that cost and coverage conflict.
- Availability: each employee has 2 random days off.
- `r`: stream base (incident 4, triage 2, review 3, QA 3) plus noise in {-1, 0, +1} with probabilities (0.2, 0.6, 0.2), clipped to 1..5.
- `d`: ordinary week is 1 everywhere except sprint end (Thursday and Friday, hours 6 to 11) which is 2. Release week is the same, plus Friday hours 4 to 9 set to 3 and the rest of Friday set to 2.
- Instances: `ordinary_week`, `release_week` (required, promised in the abstract). Optional stress variants: `lean_team` (14 employees, release-week demand) and `skill_scarce` (release-week demand, only 3 seniors).

### 3.2 Representation (DECIDED)

A schedule is an integer vector `x` of length N with `x[i] in {0, ..., E}`. Search space size is (E+1)^N, which is 21^336 for E = 20. Invalid schedules (double-booking, unavailability) are representable and handled by a penalty.

### 3.3 Objectives and fitness (DECIDED)

Per slot `i`, with `s_i = skill[x_i, stream_i]` (0 if unfilled):

- If filled: `shortfall_i = max(0, r_i - s_i)`, `surplus_i = max(0, s_i - r_i)` (no cap on surplus).
- If unfilled: `shortfall_i = 2 * r_i`, `surplus_i = 0`.

Objectives:

- Coverage (MAX): `C = sum_i ( surplus_i - lambda * d_i * shortfall_i )`, with lambda = 3.
- Labor cost (MIN): `K = sum_i wage[x_i]` (slots are 1 hour, `wage[0] = 0`). Base wages only, no overtime premium.
- Overtime (MIN): `O = sum_e max(0, hours_e - 40)`, where `hours_e` = number of slots with `x_i = e`.

Fitness (MAX): `f(x) = 0.6 * C_norm - 0.3 * K_norm - 0.1 * O_norm - P(x)`.

pymoo minimizes, so the pymoo objective is `F = -f`.

### 3.4 Penalty (DECIDED)

`P(x) = M * (V_double + V_avail)`, M = 2.

- `V_double`: for each (day, hour) row of 4 slots, (number of nonzero entries) minus (number of distinct nonzero entries), summed over rows.
- `V_avail`: number of slots with `x_i != 0` and `avail[x_i, day_i] == False`.
- There is no daily-hours cap in the penalty. Overtime above 40 hours per week is soft (handled by O).

### 3.5 Normalization (min-max, bounds computed once per instance)

- `C_norm = (C - C_worst) / (C_best - C_worst)`, with `C_worst = -lambda * sum_i d_i * 2 * r_i` (all slots empty) and `C_best = sum_i (5 - r_i)` (all slots at level 5, a loose upper bound). DECIDED.
- `K_norm = K / (N * max_wage)`. DECIDED.
- `O_norm = O / O_max`. PROPOSED definition: `maxhours_e = 12 * (number of available days of e)`; assign N hours greedily to employees in descending `maxhours_e` up to their maximum, and `O_max = sum_e max(0, assigned_e - 40)`. Log the value per instance.
- Because P is not normalized, `f` can be far below 0 for invalid schedules. That is intended.

### 3.6 Algorithm and operators (DECIDED unless noted)

- Genetic algorithm in pymoo 0.6.2 (verified importable: `pymoo.algorithms.soo.nonconvex.ga.GA`, `pymoo.operators.crossover.ux.UniformCrossover`, `pymoo.operators.selection.tournament.TournamentSelection`, `pymoo.operators.sampling.rnd.IntegerRandomSampling`, `pymoo.core.mutation.Mutation`, `get_termination("n_eval", B)`).
- Initial population: uniform random integers in 0..E per slot (same distribution as the random baseline).
- Selection: binary tournament (pymoo default for GA). Crossover: uniform crossover. Mutation: custom swap mutation (exchange the employee IDs at two random distinct slot positions); number of swaps per offspring is TUNABLE (try 1, 3, 10).
- Elitism: pymoo's GA survival (`FitnessSurvival`) keeps the best individuals across parents and offspring. Add a test that best fitness never decreases between generations.
- Population size and generations are TUNABLE; default pop 100 x 200 generations = 20,000 evaluations (budget B).
- Known risk: a swap never changes K or O (it rearranges the same people). Mutation can improve only C and the violations; K and O can change only through crossover and the starting population. If pilot runs show K and O not improving, add a rare reassign mutation (set one slot to a random employee or 0), log it, and note that the abstract must be updated.

### 3.7 Baseline and experiment protocol (DECIDED, responds to grader feedback)

- Baseline: random search with the same evaluation budget B as the GA. It draws schedules uniformly from the same space (0 allowed), scores them with the same `evaluate`, and keeps the best.
- Same `evaluate` function, same count of evaluations (assert both counts equal, including how the GA's initial population is counted).
- 30 independent runs per method per instance (seeds 0 to 29, same seed list for both methods).
- Record for each run: best-so-far fitness at every checkpoint (every 100 evaluations), and the final best schedule's metrics.
- Statistics: `scipy.stats.mannwhitneyu` on the 30 final best fitness values per method, two-sided, alpha = 0.05. Also report the mean fitness of all randomly sampled schedules as a reference.
- Expectation to note in results: uniform random schedules carry roughly 100 constraint violations (about 90 unavailable assignments and 20 double-bookings), so their fitness is dominated by the penalty and the GA will win by a wide margin. OPTIONAL stronger baseline: a feasibility-aware random sampler (for each slot pick a random employee who is available and not already used in that hour). Report both if time allows.

### 3.8 Metrics reported per final schedule

`f`, `C`, `K` (dollars), `O` (hours), `V_double`, `V_avail`, number of unfilled slots, fraction of slots meeting required skill (`x_i != 0` and `s_i >= r_i`), and total shortfall at peak slots (`d == 3`).

### 3.9 Landscape analysis and ablation (supports 1.5, 1.6, 1.7)

- Plateau measure: from (a) random schedules and (b) GA final bests, sample 10,000 random swaps each and report the fraction with identical fitness (tolerance 1e-12).
- Conflict between objectives: scatter of cost versus coverage for the 30 final solutions per instance.
- Naive-fitness ablation: run the same GA with a naive fitness (coverage = `sum_i (s_i - r_i)` with unfilled counted as skill 0, no lambda, no demand weighting; same weights, own min-max normalization, same penalty). Evaluate its final schedules with the metrics in 3.8. Goal: show the naive score can look good while peak shortfall is worse, justifying the asymmetric demand-weighted fitness.

### 3.10 Live demo

`demo.py --instance data/instances/release_week.npz --seed 1 --budget 4000` loads an instance from the repo, runs a shortened GA (about 20 to 30 seconds), prints one log line per generation (generation, best fitness, C, K, O, violations), and saves a convergence plot. It must not crash. Keep a saved output and screen recording as a fallback.

## 4. Repo layout and tooling

Python 3.10+. Dependencies: numpy, scipy, matplotlib, pandas, pymoo==0.6.2, pytest.

```
project_abstract.md
PROJECT_CONTEXT.md      (this file)
DECISIONS.md            (log of deviations and tuned values)
requirements.txt
data/generate_instances.py
data/instances/*.npz
src/instance.py         load_instance(path) -> Instance
src/fitness.py          evaluate(x, inst) -> dict ; evaluate_batch(X, inst)
src/random_search.py
src/ga.py               pymoo Problem, SwapMutation, run_ga(inst, budget, seed, ...)
src/landscape.py
src/naive_fitness.py
experiments/run_experiments.py
experiments/analyze.py
results/                (csv, figures)
tests/
demo.py
```

`evaluate(x, inst)` returns a dict with `f, C, K, O, C_norm, K_norm, O_norm, V_double, V_avail, P, unfilled, frac_meeting_skill, peak_shortfall`. Performance matters: use numpy only, no per-slot Python loops (roughly 50 microseconds per call is the target; 4.8 million calls are needed for 4 instances).

## 5. Implementation steps (each is a self-contained task)

**S0. Scaffold.** Create the layout, `requirements.txt`, empty `DECISIONS.md`. Accept: `pytest` runs.

**S1. Instance generator and loader.** Implement 3.1. Accept: `ordinary_week` and `release_week` generate deterministically; shapes match the schema; a cheapest-first greedy schedule has O > 0 (so cost and overtime genuinely conflict), and wages correlate positively with skill; a test checks determinism and schema.

**S2. Fitness module.** Implement 3.3 to 3.5, 3.8. Accept: tiny hand-computed instance (2 to 3 employees, 4 to 8 slots, values worked out in the test file) matches C, K, O, violations; all-empty schedule gives `C_norm = 0` and `K_norm = 0`; swap invariant test (a swap leaves K and O unchanged); `evaluate_batch` equals looped `evaluate`; speed benchmark printed.

**S3. Random search, GA, equal-budget harness.** Implement 3.6 and 3.7 (`run_random_search`, `run_ga`). Accept: both use `evaluate`; assert equal evaluation counts; best-so-far never decreases for the GA; same seed gives the same result; GA beats random search on a quick run.

**S4. Pilot and tuning.** Three pilot runs per method on `release_week`. Check whether K and O improve in GA runs (see the swap risk in 3.6). Tune population, swaps per offspring, crossover probability lightly, then freeze and record in `DECISIONS.md`. Accept: written pilot notes with the frozen configuration and the final budget B.

**S5. Experiment runner.** `run_experiments.py` runs 30 seeds x {GA, random} x each instance and writes CSVs: per-run final metrics and per-checkpoint best-so-far. Accept: resumable, runtime logged, counts per method per instance are 30.

**S6. Analysis.** `analyze.py` makes Mann-Whitney results per instance, a convergence plot per instance (mean best-so-far with a band, GA versus random on the same axes), and a comparison table. Accept: figures saved in `results/`, statistics in a CSV and a short markdown summary.

**S7. Landscape and ablation.** Implement 3.9. Accept: plateau fractions, cost versus coverage scatter, and ablation comparison table saved in `results/`.

**S8. Instance-level analysis notes.** For one instance where the GA wins by a lot and one where it is closest or weakest, produce data-backed notes (for example, shortfall left at `d == 3` slots, skilled-employee scarcity). Accept: a markdown file with numbers and the figure names it relies on.

**S9. Demo script.** Implement 3.10. Accept: runs end to end on `release_week` in about 30 seconds, no crash, saved fallback output.

**S10 (owner, not agents).** Slides (8 to 12) following section 1, rehearsal twice on the presenting machine, practice Q&A.

Dependencies: S1 and S2 can run in parallel once 3.1 is fixed. S3 needs S1 and S2. S4 needs S3. S5 needs S4. S6, S7 and S8 need S5 (S7 can start after S3). S9 needs S3.

## 6. Cut list if time runs short (in order)

1. Stress variants (`lean_team`, `skill_scarce`). 2. Naive-fitness ablation. 3. Landscape sampling. 4. Feasibility-aware random baseline.

Protect: the equal-budget comparison, the Mann-Whitney test, the convergence plots, instance-level analysis for the two required instances, and a live run that does not crash.
