"""Exact baseline: the best possible schedule, by integer programming.

The whole problem is written as linear equations and given to a solver (HiGHS,
through scipy). The solver returns the best schedule and proves that no other
schedule can have a higher fitness value.

Variables:
- y[slot, e] = 1 if employee e works that slot, else 0 (e = 0 means unfilled)
- overtime[e] = hours employee e works past 40

Maximize   sum of value[slot, e] * y[slot, e]  -  overtime cost * sum of overtime[e]

Rules:
1. every slot has exactly one choice
2. nobody works two streams in the same hour
3. nobody works on a day off (those y are fixed to 0)
4. overtime[e] >= hours[e] - 40, and overtime[e] >= 0
"""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from src.fitness import N_STREAMS, OVERTIME_THRESHOLD, WEIGHTS
from src.greedy import overtime_cost, slot_values

TIME_LIMIT_SECS = 300


def solve_exact(inst, weights=WEIGHTS):
    """Return the proven optimal schedule, or raise if the solver cannot prove it."""
    n_slots, n_ids = inst.n_slots, inst.n_employees + 1
    n_y = n_slots * n_ids

    # The solver wants one long list of variables: all y first, then overtime.
    # These tables hold the position of each variable in that list.
    y = np.arange(n_y).reshape(n_slots, n_ids)
    overtime = n_y + np.arange(n_ids)  # entry 0 (unfilled) is never used

    # milp minimizes, so the values get a minus sign.
    costs = np.concatenate(
        [-slot_values(inst, weights).ravel(), np.full(n_ids, overtime_cost(inst, weights))]
    )

    # Rule 3: y is at most 1 on a working day and at most 0 on a day off.
    y_max = inst.avail[:, inst.day].T.astype(float)
    upper = np.concatenate([y_max.ravel(), np.full(n_ids, np.inf)])

    # Every rule below is one row: low <= (sum of some variables) <= high.
    n_hours = n_slots // N_STREAMS
    n_rules = n_slots + n_hours * inst.n_employees + inst.n_employees
    A = lil_matrix((n_rules, len(costs)))  # sparse: almost all entries are 0
    low, high = np.full(n_rules, -np.inf), np.zeros(n_rules)
    row = 0

    for slot in range(n_slots):  # rule 1
        A[row, y[slot]] = 1
        low[row] = high[row] = 1
        row += 1
    for first in range(0, n_slots, N_STREAMS):  # rule 2
        for e in range(1, n_ids):
            A[row, y[first : first + N_STREAMS, e]] = 1
            high[row] = 1
            row += 1
    for e in range(1, n_ids):  # rule 4, written as hours - overtime <= 40
        A[row, y[:, e]] = 1
        A[row, overtime[e]] = -1
        high[row] = OVERTIME_THRESHOLD
        row += 1
    assert row == n_rules

    whole_number = np.concatenate(
        [np.ones(n_y), np.zeros(n_ids)]
    )  # only y must be 0 or 1
    result = milp(
        costs,
        constraints=LinearConstraint(A.tocsr(), low, high),
        bounds=Bounds(0, upper),
        integrality=whole_number,
        # Gap 0: do not stop at "almost optimal" (the solver's default is 0.01%).
        options={"mip_rel_gap": 0, "time_limit": TIME_LIMIT_SECS},
    )
    if result.status != 0:  # 0 means proven optimal
        raise RuntimeError(f"no proven optimum: {result.message}")

    # In each slot, the chosen employee is the one whose y is 1.
    return result.x[:n_y].reshape(n_slots, n_ids).argmax(axis=1)
