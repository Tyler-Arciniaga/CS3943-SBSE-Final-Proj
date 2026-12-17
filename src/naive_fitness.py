"""Naive-fitness ablation (spec 3.9).

"Ablation" means to remove one idea and see what breaks. Here the removed idea is our
coverage term: shortfall weighted by lambda = 3 and by demand d. The naive
coverage simply adds up skill minus required skill over all slots as so:

    C_naive = sum_i (s_i - r_i)        (an empty slot counts as skill 0)

So one extra skill point anywhere cancels one missing point anywhere, even at a
release-day peak. Everything else is unchanged: same weights, same cost and
overtime terms, same penalty, and its own min-max normalization:

    C_worst = sum_i (0 - r_i)    (all slots empty)
    C_best  = sum_i (5 - r_i)    (all slots at skill 5)

The GA is run with this fitness, and its final schedules are then judged with
the REAL metrics (src/fitness.evaluate). This is meant to answer the question: does a schedule that
looks good to the naive score leave more shortfall where demand is highest?
"""

import numpy as np

from src.feasible_ga import run_ga_feasible
from src.fitness import MAX_SKILL, W_COST, W_COVERAGE, W_OVERTIME, evaluate_batch
from src.ga import run_ga


def evaluate_naive_batch(X, inst):
    """Naive fitness of many schedules (one per row). Returns f, C and C_norm."""
    X = np.asarray(X)
    real = evaluate_batch(X, inst)  # cost, overtime and penalty are shared

    s = inst.skill[X, inst.stream]  # skill[0] = 0, so empty slots count as skill 0
    C = np.sum(s - inst.r, axis=1)
    C_worst = -np.sum(inst.r)
    C_best = np.sum(MAX_SKILL - inst.r)
    C_norm = (C - C_worst) / (C_best - C_worst)

    f = (
        W_COVERAGE * C_norm
        - W_COST * real["K_norm"]
        - W_OVERTIME * real["O_norm"]
        - real["P"]
    )
    return {"f": f, "C": C, "C_norm": C_norm}


def run_ga_naive(inst, budget, seed):
    """The frozen GA, but maximizing the naive fitness instead of ours."""
    return run_ga(inst, budget, seed, fitness=evaluate_naive_batch)


def run_ga_feasible_naive(inst, budget, seed):
    """The same for the feasibility-preserving GA (src/feasible_ga.py)."""
    return run_ga_feasible(inst, budget, seed, fitness=evaluate_naive_batch)
