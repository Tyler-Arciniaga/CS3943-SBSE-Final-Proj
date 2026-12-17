"""GA with feasibility-preserving operators (added after the demo feedback).

A schedule is "feasible" (valid) if it breaks no hard rule: nobody is
double-booked in an hour and nobody works on a day off. With the operators in
src/ga.py most children of a valid schedule are invalid, so the evaluations
spent on them are wasted. The operators here never ADD a violation:

- Crossover: a child copies whole hours (4 streams) from one parent or the other.
- Swap: only exchange two people who can both work in their new slots.
- Reassign: only give a slot to someone who can work it (or empty it).

So valid parents always have valid children. The initial population is still
uniform random, as in src/ga.py so it starts
with many violations. The penalty in the fitness is what removes those.

Everything else (selection, survival, fitness, budget) is the GA from src/ga.py.
"""

import numpy as np
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation

from src.fitness import N_STREAMS
from src.ga import CROSSOVER_PROB, POP_SIZE, run_ga

# Frozen after experiments/feasible_pilot.py (see DECISIONS.md). Do not tune on the
# experiment results.
N_SWAPS = 1  # swaps per child
REASSIGN_PROB = 1.0  # chance that a child also has one slot reassigned (1 = always)
MAX_SWAP_TRIES = 100  # random pairs to try before giving up on a swap


def can_work(x, slot, employee, inst):
    """True if `employee` breaks no hard rule when working `slot` of schedule x."""
    if employee == 0:  # leaving a slot unfilled is always allowed
        return True
    if not inst.avail[employee, inst.day[slot]]:
        return False
    first = slot - slot % N_STREAMS  # the hour's 4 slots are next to each other
    hour = range(first, first + N_STREAMS)
    return all(x[other] != employee for other in hour if other != slot)


class HourCrossover(Crossover):
    """Uniform crossover on whole hours instead of single slots.

    Both hard rules can be checked inside one hour, so an hour that is valid in
    the parent is still valid in the child. Mixing single slots could put the same
    person twice in one hour.
    """

    def __init__(self, prob=CROSSOVER_PROB):
        super().__init__(2, 2, prob=prob)  # 2 parents, 2 children

    def _do(self, problem, X, *args, random_state=None, **kwargs):
        # X[0] and X[1] hold the first and second parent of every mating.
        _, n_matings, n_slots = X.shape
        # One coin flip per hour, repeated for its 4 slots.
        flip = random_state.random((n_matings, n_slots // N_STREAMS)) < 0.5
        flip = np.repeat(flip, N_STREAMS, axis=1)
        return np.stack([np.where(flip, X[1], X[0]), np.where(flip, X[0], X[1])])


class FeasibleMutation(Mutation):
    """Swap mutation, then maybe a reassign, using only moves that are allowed."""

    def __init__(self, n_swaps=N_SWAPS, reassign_prob=REASSIGN_PROB):
        super().__init__()  # every child is mutated
        self.n_swaps = n_swaps
        self.reassign_prob = reassign_prob

    def _do(self, problem, X, *args, random_state=None, **kwargs):
        Y = X.copy()
        for child in Y:
            for _ in range(self.n_swaps):
                self.swap(child, problem.inst, random_state)
            if random_state.random() < self.reassign_prob:
                self.reassign(child, problem.inst, random_state)
        return Y

    def swap(self, x, inst, rng):
        """Draw random pairs of slots until one can be swapped, then swap it."""
        for _ in range(MAX_SWAP_TRIES):
            i, j = rng.choice(len(x), size=2, replace=False)
            if x[i] == x[j]:
                continue  # same person (or both empty): nothing would change
            x[i], x[j] = x[j], x[i]
            if can_work(x, i, x[i], inst) and can_work(x, j, x[j], inst):
                return
            x[i], x[j] = x[j], x[i]  # not allowed: undo and try another pair

    def reassign(self, x, inst, rng):
        """Give one random slot to a random employee who can work it, or empty it."""
        slot = rng.integers(len(x))
        options = [
            e for e in range(inst.n_employees + 1)
            if e != x[slot] and can_work(x, slot, e, inst)
        ]  # fmt: skip
        if options:
            x[slot] = rng.choice(options)


def run_ga_feasible(
    inst,
    budget,
    seed,
    pop_size=POP_SIZE,
    n_swaps=N_SWAPS,
    reassign_prob=REASSIGN_PROB,
    crossover_prob=CROSSOVER_PROB,
    **kwargs,
):
    """Run the GA in src/ga.py with the operators above. Returns a RunResult."""
    return run_ga(
        inst,
        budget,
        seed,
        pop_size=pop_size,
        crossover=HourCrossover(crossover_prob),
        mutation=FeasibleMutation(n_swaps, reassign_prob),
        **kwargs,
    )
