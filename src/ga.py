"""Genetic algorithm in pymoo (spec 3.6).

The GA keeps a population of schedules. Each generation it:

1. Selection: picks parents by binary tournament (draw 2 at random, the fitter
   one wins), so good schedules reproduce more often.
2. Crossover: uniform crossover, a child takes each slot from one parent or the
   other with a 50/50 coin flip.
3. Mutation: swap mutation, exchanges the employees of two slots. Rarely, a
   reassign mutation also gives one slot to a random employee (or empties it).
4. Survival: parents and children compete and only the best pop_size stay. This
   is elitism: the best schedule found can never be lost.

pymoo always MINIMIZES, so it is given F = -f (f is our fitness, to maximize).
"""

import numpy as np
from pymoo.algorithms.soo.nonconvex.ga import (
    GA,
    FitnessSurvival,
    comp_by_cv_and_fitness,
)
from pymoo.core.mutation import Mutation
from pymoo.core.problem import Problem
from pymoo.operators.crossover.ux import UniformCrossover
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.operators.selection.tournament import TournamentSelection

from src.fitness import evaluate_batch
from src.run_result import make_result

# Frozen after the pilot step (S4, see DECISIONS.md). Do not tune on the
# experiment results.
POP_SIZE = 50
N_SWAPS = 1  # swaps per child
REASSIGN_PROB = 0.1  # chance that a child also has one slot reassigned
CROSSOVER_PROB = 0.9


class StaffingProblem(Problem):
    """Tells pymoo what a solution looks like and how to score it."""

    def __init__(self, inst, fitness=None):
        # One integer variable per slot, from 0 (unfilled) to E, one objective.
        super().__init__(
            n_var=inst.n_slots, n_obj=1, xl=0, xu=inst.n_employees, vtype=int
        )
        self.inst = inst
        self.fitness = (
            fitness  # None = our fitness; the naive one for the ablation (S7)
        )
        self.all_f = []  # fitness of every schedule scored, in order

    def _evaluate(self, X, out, *args, **kwargs):
        # X holds one schedule per row. Rule violations are already part of f
        # (the penalty), so pymoo needs no separate constraints.
        fitness = self.fitness or evaluate_batch
        f = fitness(X, self.inst)["f"]
        self.all_f.extend(f)
        out["F"] = -f[:, None]


class SwapMutation(Mutation):
    """Exchange the employee IDs at two random, different slots, n_swaps times.

    A swap moves people around but nobody gains or loses hours, so it never
    changes cost (K) or overtime (O). Only coverage and violations can change.
    That is why SwapAndReassignMutation below adds a second move.
    """

    def __init__(self, n_swaps=N_SWAPS):
        super().__init__()  # every child is mutated
        self.n_swaps = n_swaps

    def _do(self, problem, X, *args, random_state=None, **kwargs):
        Y = X.copy()
        for child in Y:
            for _ in range(self.n_swaps):
                i, j = random_state.choice(len(child), size=2, replace=False)
                child[i], child[j] = child[j], child[i]
        return Y


class SwapAndReassignMutation(SwapMutation):
    """Swap mutation, then with a small probability reassign one random slot.

    Reassigning sets the slot to any employee or 0 (unfilled). Unlike a swap, it
    can fill an empty slot and change who works how many hours (so K and O).
    """

    def __init__(self, n_swaps=N_SWAPS, reassign_prob=REASSIGN_PROB):
        super().__init__(n_swaps)
        self.reassign_prob = reassign_prob

    def _do(self, problem, X, *args, random_state=None, **kwargs):
        Y = super()._do(problem, X, random_state=random_state)  # swaps first
        for child in Y:
            if random_state.random() < self.reassign_prob:
                slot = random_state.integers(len(child))
                child[slot] = random_state.integers(problem.inst.n_employees + 1)
        return Y


def run_ga(
    inst,
    budget,
    seed,
    pop_size=POP_SIZE,
    n_swaps=N_SWAPS,
    reassign_prob=REASSIGN_PROB,
    crossover_prob=CROSSOVER_PROB,
    on_generation=None,
    fitness=None,
    crossover=None,
    mutation=None,
):
    """Run the GA for exactly `budget` evaluations and return a RunResult.

    The initial population counts toward the budget, so the number of
    generations (initial one included) is budget / pop_size.

    on_generation(generation, best_x), if given, is called after every
    generation, for logging.

    fitness is the function the GA maximizes (None = evaluate_batch). Leave it alone except for the
    naive-fitness ablation (src/naive_fitness.py). The returned
    metrics always come from the real `evaluate`.

    crossover and mutation replace the default operators (None = the ones in this
    file). Only src/feasible_ga.py uses them.
    """
    if budget <= 0 or budget % pop_size != 0:
        raise ValueError(
            f"budget ({budget}) must be a multiple of pop_size ({pop_size})"
        )

    problem = StaffingProblem(inst, fitness)
    algorithm = GA(
        pop_size=pop_size,
        sampling=IntegerRandomSampling(),  # initial population: uniform in 0..E
        selection=TournamentSelection(func_comp=comp_by_cv_and_fitness, pressure=2),
        crossover=crossover or UniformCrossover(prob=crossover_prob),
        mutation=mutation or SwapAndReassignMutation(n_swaps, reassign_prob),
        survival=FitnessSurvival(),  # elitism
        eliminate_duplicates=True,  # a child identical to another is remade
    )
    algorithm.setup(problem, termination=("n_eval", budget), seed=seed)

    generation_best = []
    while algorithm.has_next():
        algorithm.next()  # one generation
        best = np.argmin(algorithm.pop.get("F")[:, 0])
        best_x = algorithm.pop.get("X")[best]
        generation_best.append(-algorithm.pop.get("F")[best, 0])
        if on_generation:
            on_generation(len(generation_best), best_x)

    # Thanks to elitism the last generation's best_x is the best ever found.
    return make_result(inst, best_x, problem.all_f, budget, generation_best)
