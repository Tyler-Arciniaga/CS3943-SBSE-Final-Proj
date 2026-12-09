"""Landscape analysis (spec 3.9).

The "fitness landscape" is the picture of fitness over all schedules, where two
schedules are neighbours if one move (i.e. a single swap) turns one into the other.

A PLATEAU is a flat region: many neighbours have exactly the same fitness, so the
search gets no signal about which way is uphill. We measure it by sampling:
take a schedule, make one random swap, and check whether fitness changed.

We also count how many swaps improve fitness. Near a LOCAL OPTIMUM almost no
single swap improves it, even if better schedules exist further away.
"""

import numpy as np

from src.fitness import evaluate_batch

TOLERANCE = 1e-12  # fitness differences this small count as "equal"


def swap_neighbours(starts, n, rng):
    """Make n neighbours: pick a random start schedule, swap two distinct slots.

    starts has shape (S, N), one start schedule per row. Returns (which, Y):
    which[k] is the row of `starts` that neighbour Y[k] came from.
    """
    n_slots = starts.shape[1]
    which = rng.integers(len(starts), size=n)
    i = rng.integers(n_slots, size=n)
    j = (
        i + rng.integers(1, n_slots, size=n)
    ) % n_slots  # j != i, every other slot equally likely

    Y = starts[which].copy()
    rows = np.arange(n)
    Y[rows, i] = starts[which, j]
    Y[rows, j] = starts[which, i]
    return which, Y


def swap_effects(starts, inst, n, rng, fitness=evaluate_batch):
    """Sample n random swaps from `starts` and summarize how fitness changes.

    Returns fractions of the n swaps:
    - no_op:   the two slots held the same ID, so the schedule did not change at all
    - equal:   fitness unchanged (includes no_op). This is the plateau measure.
    - better / worse: fitness went up / down
    - new_violation: the swap added a double-booking or an unavailable assignment
      (moving someone to another hour can do that; each one costs 2 fitness)
    and mean_change_when_worse, how far a worsening swap drops fitness on average.
    """
    starts = np.asarray(starts)
    which, Y = swap_neighbours(starts, n, rng)

    f_start = fitness(starts, inst)["f"][which]
    f_new = fitness(Y, inst)["f"]
    # The penalty P is the same for every fitness we use, so take it from evaluate_batch.
    p_start = evaluate_batch(starts, inst)["P"][which]
    p_new = evaluate_batch(Y, inst)["P"]
    change = f_new - f_start

    equal = np.abs(change) <= TOLERANCE
    better = change > TOLERANCE
    worse = change < -TOLERANCE
    no_op = np.all(Y == starts[which], axis=1)

    return {
        "n_swaps": n,
        "no_op": no_op.mean(),
        "equal": equal.mean(),
        "better": better.mean(),
        "worse": worse.mean(),
        "new_violation": (p_new > p_start).mean(),
        "mean_change_when_worse": change[worse].mean() if worse.any() else 0.0,
    }
