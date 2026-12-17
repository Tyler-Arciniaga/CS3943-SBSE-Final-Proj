"""Tests for the feasibility-preserving operators (src/feasible_ga.py)."""

from pathlib import Path

import numpy as np
import pytest

from src.feasible_ga import FeasibleMutation, HourCrossover, can_work, run_ga_feasible
from src.fitness import evaluate, evaluate_batch
from src.ga import StaffingProblem
from src.instance import load_instance
from src.random_search import draw_feasible, draw_uniform

INSTANCE_DIR = Path(__file__).parent.parent / "data" / "instances"


@pytest.fixture(scope="module", params=["ordinary_week", "release_week"])
def inst(request):
    return load_instance(INSTANCE_DIR / f"{request.param}.npz")


def violations(X, inst):
    m = evaluate_batch(X, inst)
    return m["V_double"] + m["V_avail"]


def with_empty_slots(X, rng):
    """Empty about 10% of the slots, so the moves also meet unfilled slots."""
    return np.where(rng.random(X.shape) < 0.1, 0, X)


def mutate(X, inst, **settings):
    return FeasibleMutation(**settings)._do(
        StaffingProblem(inst), X, random_state=np.random.default_rng(1)
    )


def test_can_work_agrees_with_the_penalty(inst):
    # Put every employee in one slot of a valid schedule and compare with evaluate.
    rng = np.random.default_rng(0)
    for x in draw_feasible(inst, 20, rng):
        slot = rng.integers(inst.n_slots)
        for employee in range(inst.n_employees + 1):
            changed = x.copy()
            changed[slot] = employee
            assert can_work(x, slot, employee, inst) == (violations([changed], inst)[0] == 0)


@pytest.mark.parametrize("settings", [
    {"n_swaps": 1, "reassign_prob": 0.0},
    {"n_swaps": 10, "reassign_prob": 0.0},
    {"n_swaps": 0, "reassign_prob": 1.0},
    {"n_swaps": 5, "reassign_prob": 1.0},
])  # fmt: skip
def test_mutation_never_adds_a_violation(inst, settings):
    rng = np.random.default_rng(0)
    valid = with_empty_slots(draw_feasible(inst, 300, rng), rng)
    invalid = draw_uniform(inst, 300, rng)  # like the initial population

    assert violations(mutate(valid, inst, **settings), inst).max() == 0
    assert np.all(
        violations(mutate(invalid, inst, **settings), inst) <= violations(invalid, inst)
    )


def test_swap_moves_exactly_two_people_and_keeps_cost_and_hours(inst):
    X = draw_feasible(inst, 300, np.random.default_rng(0))
    original = X.copy()

    Y = mutate(X, inst, n_swaps=1, reassign_prob=0.0)

    np.testing.assert_array_equal(X, original)  # parents are left untouched
    assert np.all((Y != X).sum(axis=1) == 2)  # an allowed swap was always found
    np.testing.assert_array_equal(np.sort(Y, axis=1), np.sort(X, axis=1))


def test_reassign_changes_one_slot_and_reaches_every_option(inst):
    X = np.repeat(draw_feasible(inst, 1, np.random.default_rng(0)), 20_000, axis=0)

    Y = mutate(X, inst, n_swaps=0, reassign_prob=1.0)

    assert np.all((Y != X).sum(axis=1) == 1)
    assert set(np.unique(Y[Y != X])) == set(range(inst.n_employees + 1))  # 0 included


def test_crossover_copies_whole_hours(inst):
    rng = np.random.default_rng(0)
    X = np.stack([draw_uniform(inst, 50, rng), draw_uniform(inst, 50, rng)])

    children = HourCrossover()._do(StaffingProblem(inst), X, random_state=rng)

    def hours(a):
        return a.reshape(50, -1, 4)

    from_first = (hours(children[0]) == hours(X[0])).all(axis=2)
    from_second = (hours(children[0]) == hours(X[1])).all(axis=2)
    assert np.all(from_first | from_second)
    assert 0.45 < from_second.mean() < 0.55  # a fair coin flip per hour
    # The second child gets the hours that the first one did not take.
    np.testing.assert_array_equal(children[0] + children[1], X[0] + X[1])


def test_valid_parents_always_have_valid_children(inst):
    rng = np.random.default_rng(0)
    X = np.stack([with_empty_slots(draw_feasible(inst, 300, rng), rng) for _ in range(2)])

    children = HourCrossover()._do(StaffingProblem(inst), X, random_state=rng)

    for child in children:
        assert violations(mutate(child, inst, n_swaps=3, reassign_prob=1.0), inst).max() == 0


def test_run_uses_the_budget_is_seeded_and_keeps_the_best(inst):
    first = run_ga_feasible(inst, budget=2000, seed=3)
    second = run_ga_feasible(inst, budget=2000, seed=3)
    other = run_ga_feasible(inst, budget=2000, seed=4)

    assert first.n_evals == 2000
    np.testing.assert_array_equal(first.best_x, second.best_x)
    assert not np.array_equal(first.best_x, other.best_x)
    assert np.all(np.diff(first.generation_best) >= 0)  # elitism
    assert first.metrics == evaluate(first.best_x, inst)
