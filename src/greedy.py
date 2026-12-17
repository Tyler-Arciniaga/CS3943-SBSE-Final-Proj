"""Greedy baseline: build one schedule with a naive rule, no search.

Fill the slots one at a time. In each slot put the allowed employee who adds the
most to the fitness f (or nobody, if that happens to be best), and never go back to change
an earlier choice. No randomness, so there is one result per instance.
"""

import numpy as np

from src.feasible_ga import can_work
from src.fitness import LAMBDA, OVERTIME_THRESHOLD, WEIGHTS


def slot_values(inst, weights=WEIGHTS):
    """What each choice adds to f: a table with one row per slot, one column per
    employee ID (column 0 = unfilled).

    Coverage and cost are sums over slots, so each slot's part can be computed on
    its own. For a valid schedule without overtime, adding up the 336 chosen
    values gives exactly f. Only overtime depends on the other slots.
    """
    w_coverage, w_cost, _ = weights
    b = inst.bounds
    s = inst.skill[:, inst.stream].T  # (N, E+1) skill of each employee in each slot
    r, d = inst.r[:, None], inst.d[:, None]  # as columns, to line up with s

    shortfall = np.maximum(0, r - s)
    shortfall[:, 0] = 2 * inst.r  # unfilled counts double, as in evaluate_batch
    surplus = np.maximum(0, s - r)
    coverage = surplus - LAMBDA * d * shortfall

    # C_norm = (C - C_worst) / range, so each slot carries 1/N of C_worst.
    coverage_norm = (coverage - b.C_worst / inst.n_slots) / (b.C_best - b.C_worst)
    cost_norm = inst.wage / b.K_max
    return w_coverage * coverage_norm - w_cost * cost_norm


def overtime_cost(inst, weights=WEIGHTS):
    """How much f drops for each hour someone works past 40 hours a week."""
    O_max = inst.bounds.O_max
    w_overtime = weights[2]
    return w_overtime / O_max if O_max > 0 else 0.0


def run_greedy(inst, hard_first=True, weights=WEIGHTS):
    """Return the greedy schedule.

    hard_first fills the slots with the highest (demand x required skill) first, so
    they get the best people. Otherwise slots are filled in time order.
    """
    values = slot_values(inst, weights)
    extra_hour = overtime_cost(inst, weights)
    x = np.zeros(inst.n_slots, dtype=int)  # start with every slot unfilled
    hours = np.zeros(inst.n_employees + 1, dtype=int)  # hours given to each person

    order = np.arange(inst.n_slots)
    if hard_first:
        order = np.argsort(-inst.d * inst.r, kind="stable")  # ties stay in time order

    for slot in order:
        allowed = [e for e in range(inst.n_employees + 1) if can_work(x, slot, e, inst)]

        def gain(e):
            works_overtime = e != 0 and hours[e] >= OVERTIME_THRESHOLD
            return values[slot, e] - extra_hour * works_overtime

        best = max(allowed, key=gain)  # a tie goes to the lowest employee ID
        x[slot] = best
        hours[best] += 1
    return x
