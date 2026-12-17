"""Fitness, penalty and metrics (spec 3.3-3.5, 3.8).

Fitness is the score the search tries to MAXIMIZE:

    f(x) = 0.6 * C_norm - 0.3 * K_norm - 0.1 * O_norm - P(x)

C = skill coverage (more is better), K = wage cost, O = overtime hours,
P = penalty for breaking hard rules (double-booking, unavailability).

A schedule x is an integer vector with one employee ID per slot (0 = unfilled).
All the math is in evaluate_batch, which scores many schedules at once with
numpy (no per-slot Python loops). `evaluate` scores a single schedule with it.
"""

from dataclasses import dataclass

import numpy as np

W_COVERAGE = 0.6
W_COST = 0.3
W_OVERTIME = 0.1
WEIGHTS = (W_COVERAGE, W_COST, W_OVERTIME)  # only the weight sweep uses others
LAMBDA = 3  # a missing skill point hurts 3x more than an extra one helps
PENALTY_M = 2  # penalty per constraint violation
OVERTIME_THRESHOLD = 40  # weekly hours per employee before overtime starts
MAX_SKILL = 5
HOURS_PER_DAY = 12
N_STREAMS = 4  # slots in one (day, hour) row


@dataclass(frozen=True)
class Bounds:
    """Per-instance constants that scale C, K and O to comparable ranges."""

    C_worst: float
    C_best: float
    K_max: float
    O_max: float


def compute_bounds(inst):
    """Normalization bounds (spec 3.5). Use inst.bounds, which computes them once."""
    # Worst coverage: every slot empty. Best: every slot at skill 5.
    C_worst = -LAMBDA * np.sum(inst.d * 2 * inst.r)
    C_best = np.sum(MAX_SKILL - inst.r)

    # Cost if every slot went to the most expensive employee.
    K_max = inst.n_slots * inst.wage.max()

    # Most overtime: pile the N hours onto as few people as possible, starting
    # with those who can work the most hours.
    max_hours = HOURS_PER_DAY * inst.avail[1:].sum(axis=1)
    remaining = inst.n_slots
    O_max = 0
    for hours in sorted(max_hours, reverse=True):
        assigned = min(hours, remaining)
        remaining -= assigned
        O_max += max(0, assigned - OVERTIME_THRESHOLD)

    return Bounds(float(C_worst), float(C_best), float(K_max), float(O_max))


def evaluate_batch(X, inst, weights=WEIGHTS):
    """P = number of schedules. N = Number of slots.
    Score many schedules. X has shape (P, N): one schedule per row.

    weights = (coverage, cost, overtime).

    Returns a dict where every value is an array of length P.
    """
    X = np.asarray(X)
    n_schedules = len(X)
    filled = X != 0

    # Coverage
    s = inst.skill[X, inst.stream]  # (P, N) assigned skill, 0 if unfilled

    # An empty slot counts as twice the required skill missing.
    shortfall = np.where(filled, np.maximum(0, inst.r - s), 2 * inst.r)
    surplus = np.maximum(0, s - inst.r)
    C = np.sum(surplus - LAMBDA * inst.d * shortfall, axis=1)

    # Cost
    K = inst.wage[X].sum(axis=1)  # wage[0] = 0, so empty slots do not cost anything.

    # Overtime
    # One schedule at a time: count everyone's hours, then add up the hours over
    # the threshold. bincount counts how often each ID appears in the schedule.
    n_ids = inst.n_employees + 1
    O = np.zeros(n_schedules, dtype=int)
    for p in range(n_schedules):
        hours = np.bincount(X[p], minlength=n_ids)[1:]  # drop the "unfilled" count
        O[p] = np.maximum(0, hours - OVERTIME_THRESHOLD).sum()

    # Hard Violations
    # Double-booking: sort the 4 IDs of each hour so repeats sit side by side,
    # then count neighbours that are equal (ignoring empty slots).
    rows = np.sort(X.reshape(n_schedules, -1, N_STREAMS), axis=2)
    repeats = (rows[:, :, 1:] == rows[:, :, :-1]) & (rows[:, :, 1:] != 0)
    V_double = repeats.sum(axis=(1, 2))
    V_avail = np.sum(~inst.avail[X, inst.day], axis=1)  # avail[0] is always True

    # Fitness Calculations
    b = inst.bounds
    C_norm = (C - b.C_worst) / (b.C_best - b.C_worst)
    K_norm = K / b.K_max
    # O_max is 0 only if nobody could ever pass 40 hours (tiny instances).
    O_norm = O / b.O_max if b.O_max > 0 else np.zeros(n_schedules)
    # The penalty is not normalized: one violation (2) outweighs any gain in the
    # other terms (at most 1), so the search is pushed to valid schedules first.
    P = PENALTY_M * (V_double + V_avail)
    w_coverage, w_cost, w_overtime = weights
    f = w_coverage * C_norm - w_cost * K_norm - w_overtime * O_norm - P

    # --- Extra metrics for reporting (spec 3.8), not part of the fitness ---
    return {
        "f": f,
        "C": C,
        "K": K,
        "O": O,
        "C_norm": C_norm,
        "K_norm": K_norm,
        "O_norm": O_norm,
        "V_double": V_double,
        "V_avail": V_avail,
        "P": P,
        "unfilled": np.sum(~filled, axis=1),
        "frac_meeting_skill": np.mean(filled & (s >= inst.r), axis=1),
        "peak_shortfall": np.sum(shortfall * (inst.d == 3), axis=1),
    }


def evaluate(x, inst, weights=WEIGHTS):
    """Score one schedule x of length N. Returns a dict of plain numbers."""
    # convert x into a single row matrix so that we can call evaluate_batch
    batch = evaluate_batch(np.asarray(x)[None, :], inst, weights)
    return {key: values[0].item() for key, values in batch.items()}
