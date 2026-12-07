# Abstract {#abstract .unnumbered}

**Problem Statement.** Staffing refers to assigning employees with
different skills and wages to time-bound tasks and can be categorized as
a project management problem. This project focuses on a software team
covering 4 work streams (for example incident response, support triage,
code review, and QA), 7 days a week, 12 hours a day, giving $N=336$
one-hour slots. With 20 employees, there are $21^{336}$ possible weekly
schedules (21 rather than 20 since a slot could be unfilled), so
manual/exhaustive search is infeasible. The goal is maximal skill
coverage of demand at minimal wage cost and overtime. Tasks are
abstracted as recurring hourly work-stream coverage (capacity
allocation), so task durations and dependencies are out of scope.

**Solution Formulation.** A schedule is an integer vector $x$ of length
$N$, where $x_i = employee_{id}$ represents an employee assigned to slot
$i$ (0 = unfilled). Each slot is a (day, hour, work stream) tuple with a
required skill $r_i\in\{1,\dots,5\}$ (the expertise the work stream
needs that hour) and a demand multiplier $d_i\in\{1,2,3\}$ (normal,
sprint end, release day peak). The fitness function, which the algorithm
will attempt to maximize, is
$$f(x) = 0.6\,\tilde{C}(x) - 0.3\,\tilde{K}(x) - 0.1\,\tilde{O}(x) - P(x),$$
where $\tilde{C},\tilde{K},\tilde{O}$ are min-max normalized to $[0,1]$
using instance-derived bounds, and coverage is
$$C(x)=\sum_{i=1}^{N}\bigl(\mathrm{surplus}_i-\lambda\,d_i\,\mathrm{shortfall}_i\bigr).$$
Here $s_i$ is the assigned employee's skill,
$\mathrm{shortfall}_i=\max(0,r_i-s_i)$ (or alternatively $2r_i$ if the
slot is unfilled as penalty), $\mathrm{surplus}_i=\max(0,s_i-r_i)$, and
$\lambda=3$, so that shortfalls hurt more than surplus helps, especially
at peak demand. Labor cost $K=\sum_i {wage}[x_i]$, where $wage[0] = 0$,
and overtime $O=\sum_e\max(0,\mathrm{hours}_e-40)$, where $hours_e$ are
the combined hours of employee e, are minimized. The penalty is
$P(x)=2\cdot(\text{number of violations})$ where violations consist of
double-booking and unavailability. Coverage carries the largest weight
(0.6) because understaffed work streams delay delivery or leave
production issues unattended. The operators that are utilized are
crossover and swap mutation.

**Search Algorithms.** I will implement a genetic algorithm with
tournament selection, elitism, and the operators mentioned above. This
will be compared with a random search baseline given the same budget of
fitness evaluations, where each random-search run draws schedules
uniformly from the same space (unfilled slots allowed), scores them with
the same fitness function, and keeps the best one found. A GA suits this
problem because the space is massive, discrete, and involves various
plateaus (e.g. swapping equally skilled, equally paid employees changes
nothing).

**Evaluation Plan.** The GA and the random search baseline are each run
30 independent times with the same evaluation budget, and the best
fitness found in each run is recorded. The metrics report will be best
fitness, the fraction of slots meeting their required skill, cost,
overtime, constraint violations, and convergence curves. The 30
best-fitness values from each method are compared using the Mann-Whitney
U test ($\alpha=0.05$), and the mean fitness of all randomly sampled
schedules is reported as a reference for a typical random schedule.

**Expected Contribution.** This work applies SBSE to software team
staffing and contributes a demand-weighted, asymmetric coverage fitness
function with an analysis of its landscape, and empirical evidence of
how a GA compares with random search on it.

# Experimental Setup {#experimental-setup .unnumbered}

A fixed-seed computer generated benchmark of 20 employees (flat hourly
rates of \$45 for juniors, \$65 for mids and \$85 for seniors, skills 1
to 5 per work stream, PTO days) with two instances: an ordinary week and
a release week.

The genetic algorithm will also be written with pymoo.
