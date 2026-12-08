"""What one search run returns. Shared by the GA and random search (spec 3.7).

Both methods build their result with make_result, so they are counted and
measured in exactly the same way. That is what makes the comparison fair.

The "budget" is the number of schedules a run is allowed to score.
"""

from dataclasses import dataclass

import numpy as np

from src.fitness import evaluate

BUDGET = 100_000  # evaluations per run, frozen after the pilot step (S4)
CHECKPOINT_EVERY = 100  # record the best fitness every 100 evaluations


@dataclass(frozen=True)
class RunResult:
    best_x: np.ndarray  # (N,) best schedule found
    metrics: dict  # evaluate(best_x): f, C, K, O, violations, ...
    n_evals: int  # schedules actually scored
    checkpoints: np.ndarray  # evaluation counts: 100, 200, ..., budget
    best_so_far: np.ndarray  # best fitness seen up to each checkpoint
    mean_f: float  # mean fitness of every schedule scored
    # GA only: best fitness in the population after each generation.
    generation_best: np.ndarray | None = None


def make_result(inst, best_x, all_f, budget, generation_best=None):
    """Build a RunResult. all_f holds the fitness of every schedule scored, in order."""
    all_f = np.asarray(all_f)
    # Equal budget: neither method may score more or fewer schedules than allowed.
    assert len(all_f) == budget, f"scored {len(all_f)} schedules, budget is {budget}"

    checkpoints = np.arange(CHECKPOINT_EVERY, budget + 1, CHECKPOINT_EVERY)
    if len(checkpoints) == 0 or checkpoints[-1] != budget:
        checkpoints = np.append(checkpoints, budget)  # always include the end
    running_best = np.maximum.accumulate(all_f)  # best fitness after 1, 2, ... evals

    return RunResult(
        best_x=np.array(best_x),
        metrics=evaluate(best_x, inst),
        n_evals=len(all_f),
        checkpoints=checkpoints,
        best_so_far=running_best[checkpoints - 1],
        mean_f=float(all_f.mean()),
        generation_best=None if generation_best is None else np.array(generation_best),
    )
