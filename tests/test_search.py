"""S3 tests: random search, GA and the equal-budget rule (spec 3.6, 3.7)."""

from pathlib import Path

import numpy as np
import pytest

import src.ga
import src.random_search
from src.fitness import evaluate, evaluate_batch
from src.ga import POP_SIZE, StaffingProblem, SwapAndReassignMutation, SwapMutation, run_ga
from src.instance import load_instance
from src.random_search import draw_feasible, run_feasible_random_search, run_random_search

INSTANCE_DIR = Path(__file__).parent.parent / "data" / "instances"
METHODS = {"ga": run_ga, "random": run_random_search, "feasible": run_feasible_random_search}


@pytest.fixture(scope="module")
def inst():
    return load_instance(INSTANCE_DIR / "release_week.npz")


@pytest.fixture(scope="module")
def results(inst):
    """One quick run of each method, shared by several tests."""
    return {name: run(inst, budget=2000, seed=0) for name, run in METHODS.items()}


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("budget", [POP_SIZE, 1500])
def test_each_method_scores_exactly_the_budget(inst, monkeypatch, method, budget):
    # Count the schedules that really reach the fitness function, instead of
    # trusting the run's own count. Budget POP_SIZE = the GA's initial population only.
    scored = []

    def counting_evaluate_batch(X, inst):
        scored.append(len(X))
        return evaluate_batch(X, inst)

    monkeypatch.setattr(src.ga, "evaluate_batch", counting_evaluate_batch)
    monkeypatch.setattr(src.random_search, "evaluate_batch", counting_evaluate_batch)

    result = METHODS[method](inst, budget=budget, seed=0)

    assert sum(scored) == budget
    assert result.n_evals == budget


@pytest.mark.parametrize("method", METHODS)
def test_result_is_consistent(inst, results, method):
    result = results[method]

    np.testing.assert_array_equal(result.checkpoints, np.arange(100, 2001, 100))
    assert np.all(np.diff(result.best_so_far) >= 0)
    # The reported best schedule really has the reported best fitness.
    assert result.metrics == evaluate(result.best_x, inst)
    assert result.metrics["f"] == result.best_so_far[-1]
    assert result.mean_f <= result.metrics["f"]
    assert result.best_x.min() >= 0
    assert result.best_x.max() <= inst.n_employees


def test_ga_best_fitness_never_decreases_between_generations(results):
    # Elitism: the best of the surviving population cannot get worse.
    generation_best = results["ga"].generation_best

    assert len(generation_best) == 2000 / POP_SIZE
    assert np.all(np.diff(generation_best) >= 0)
    # The population's best equals the best ever seen: it was never lost.
    per_checkpoint = 100 // POP_SIZE  # generations between two checkpoints
    np.testing.assert_array_equal(
        generation_best[per_checkpoint - 1 :: per_checkpoint], results["ga"].best_so_far
    )


@pytest.mark.parametrize("method", METHODS)
def test_same_seed_gives_same_result(inst, method):
    first = METHODS[method](inst, budget=500, seed=3)
    second = METHODS[method](inst, budget=500, seed=3)
    other = METHODS[method](inst, budget=500, seed=4)

    np.testing.assert_array_equal(first.best_x, second.best_x)
    np.testing.assert_array_equal(first.best_so_far, second.best_so_far)
    assert not np.array_equal(first.best_x, other.best_x)


def test_ga_beats_random_search(results):
    assert results["ga"].metrics["f"] > results["random"].metrics["f"]


def test_ga_rejects_a_budget_it_cannot_hit_exactly(inst):
    with pytest.raises(ValueError):
        run_ga(inst, budget=150, seed=0, pop_size=100)


def test_checkpoints_include_the_final_evaluation(inst):
    result = run_random_search(inst, budget=250, seed=0)

    np.testing.assert_array_equal(result.checkpoints, [100, 200, 250])


@pytest.mark.parametrize("n_swaps", [1, 3, 10])
def test_swap_mutation_only_moves_ids_around(inst, n_swaps):
    X = np.random.default_rng(0).integers(0, inst.n_employees + 1, size=(50, inst.n_slots))
    original = X.copy()

    Y = SwapMutation(n_swaps)._do(StaffingProblem(inst), X, random_state=np.random.default_rng(1))

    np.testing.assert_array_equal(X, original)  # parents are left untouched
    np.testing.assert_array_equal(np.sort(Y, axis=1), np.sort(X, axis=1))
    changed = (Y != X).sum(axis=1)
    assert changed.max() <= 2 * n_swaps
    assert changed.sum() > 0


def test_on_generation_reports_each_generations_best(inst):
    seen = []

    result = run_ga(inst, budget=500, seed=0, on_generation=lambda g, x: seen.append((g, x)))

    assert [g for g, _ in seen] == list(range(1, 500 // POP_SIZE + 1))
    assert [evaluate(x, inst)["f"] for _, x in seen] == result.generation_best.tolist()


def test_reassign_changes_at_most_one_slot(inst):
    problem = StaffingProblem(inst)
    X = np.zeros((200, inst.n_slots), dtype=int)  # all empty, so swaps do nothing

    Y = SwapAndReassignMutation(n_swaps=1, reassign_prob=1.0)._do(
        problem, X, random_state=np.random.default_rng(0)
    )

    assert (Y != X).sum(axis=1).max() == 1  # it can fill an empty slot
    assert Y.min() >= 0
    assert Y.max() <= inst.n_employees


@pytest.mark.parametrize("reassign_prob, expected_share", [(0.0, 0.0), (0.1, 0.1)])
def test_reassign_probability(inst, reassign_prob, expected_share):
    X = np.zeros((5000, inst.n_slots), dtype=int)

    Y = SwapAndReassignMutation(reassign_prob=reassign_prob)._do(
        StaffingProblem(inst), X, random_state=np.random.default_rng(0)
    )

    # A reassign that draws 0 changes nothing, hence the factor E / (E + 1).
    share = (Y != X).any(axis=1).mean()
    assert share == pytest.approx(expected_share * 20 / 21, abs=0.01)


@pytest.mark.parametrize("name", ["ordinary_week", "release_week"])
def test_feasible_sampler_never_breaks_a_hard_rule(name):
    inst = load_instance(INSTANCE_DIR / f"{name}.npz")

    X = draw_feasible(inst, 2000, np.random.default_rng(0))
    m = evaluate_batch(X, inst)

    assert m["V_double"].max() == 0
    assert m["V_avail"].max() == 0
    assert m["unfilled"].max() == 0  # it always picks an employee
    assert X.min() >= 1
    assert X.max() <= inst.n_employees


def test_feasible_sampler_uses_every_available_employee(inst):
    # Random, not stuck on a few people: over many draws each employee shows up
    # in each stream on every day they are available.
    X = draw_feasible(inst, 2000, np.random.default_rng(0))
    for day in range(7):
        for stream in range(4):
            in_slot = X[:, (inst.day == day) & (inst.stream == stream)]
            expected = set(np.flatnonzero(inst.avail[1:, day]) + 1)
            assert set(np.unique(in_slot)) == expected


def test_feasible_beats_uniform_random_search(results):
    assert results["feasible"].metrics["f"] > results["random"].metrics["f"]
