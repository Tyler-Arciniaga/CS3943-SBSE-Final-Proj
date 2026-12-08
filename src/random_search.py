"""Random search baselines (spec 3.7).

Draw `budget` schedules at random and keep the best one. Nothing is learned from
one schedule to the next, so it shows what the GA's selection, crossover and
mutation add on top of pure chance.

Two ways to draw a schedule:

- uniform: every slot is any employee ID or 0, all equally likely. This is the
  same distribution as the GA's initial population. Almost every such schedule
  breaks the hard rules, so its fitness is dominated by the penalty.
- feasible: for each hour, pick 4 different employees who are available that
  day. Such a schedule never breaks a hard rule, so the baseline competes on
  coverage and cost, which makes it a much stronger opponent for the GA.
"""

import numpy as np

from src.fitness import N_STREAMS, evaluate_batch
from src.run_result import make_result

BATCH_SIZE = 1000  # schedules scored per numpy call (only affects speed and memory)


def draw_uniform(inst, count, rng):
    """count schedules, each slot uniform in 0..E."""
    return rng.integers(0, inst.n_employees + 1, size=(count, inst.n_slots))


def draw_feasible(inst, count, rng):
    """count schedules with no double-booking and no one working on a day off.

    For each (day, hour) row, give every employee a random number, set it to
    infinity for those not available that day, and take the 4 smallest: that is
    4 different available employees in random order, one per stream.
    """
    n_rows = inst.n_slots // N_STREAMS  # 84 (day, hour) rows
    row_day = inst.day[::N_STREAMS]  # the day of each row
    available = inst.avail[1:, row_day].T  # (rows, E): employee e+1 free in that row?
    assert available.sum(axis=1).min() >= N_STREAMS, "a day has fewer than 4 people available"

    keys = rng.random((count, n_rows, inst.n_employees))
    keys[:, ~available] = np.inf  # unavailable employees are never among the 4 smallest
    picked = np.argsort(keys, axis=2)[:, :, :N_STREAMS] + 1  # +1: column 0 is employee 1
    return picked.reshape(count, inst.n_slots)  # slot order is (day, hour, stream)


def _search(inst, budget, seed, draw):
    rng = np.random.default_rng(seed)
    all_f = []
    best_x, best_f = None, -np.inf

    while len(all_f) < budget:
        size = min(BATCH_SIZE, budget - len(all_f))
        X = draw(inst, size, rng)
        f = evaluate_batch(X, inst)["f"]
        all_f.extend(f)

        i = np.argmax(f)
        if f[i] > best_f:
            best_x, best_f = X[i], f[i]

    return make_result(inst, best_x, all_f, budget)


def run_random_search(inst, budget, seed):
    """Uniform random search (the baseline promised in the abstract)."""
    return _search(inst, budget, seed, draw_uniform)


def run_feasible_random_search(inst, budget, seed):
    """Feasibility-aware random search (the stronger, optional baseline)."""
    return _search(inst, budget, seed, draw_feasible)
