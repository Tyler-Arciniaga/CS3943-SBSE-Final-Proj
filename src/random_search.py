"""Random search baseline (spec 3.7).

Draw `budget` schedules uniformly at random and keep the best one. Nothing is
learned from one schedule to the next, so it shows what the GA's selection,
crossover and mutation add on top of pure chance.
"""

import numpy as np

from src.fitness import evaluate_batch
from src.run_result import make_result

BATCH_SIZE = 1000  # schedules scored per numpy call (only affects speed and memory)


def run_random_search(inst, budget, seed):
    """Score `budget` random schedules and return a RunResult."""
    rng = np.random.default_rng(seed)
    all_f = []
    best_x, best_f = None, -np.inf

    while len(all_f) < budget:
        size = min(BATCH_SIZE, budget - len(all_f))
        # Each slot is any employee ID or 0 (unfilled), all equally likely.
        # This is the same distribution as the GA's initial population.
        X = rng.integers(0, inst.n_employees + 1, size=(size, inst.n_slots))
        f = evaluate_batch(X, inst)["f"]
        all_f.extend(f)

        i = np.argmax(f)
        if f[i] > best_f:
            best_x, best_f = X[i], f[i]

    return make_result(inst, best_x, all_f, budget)
