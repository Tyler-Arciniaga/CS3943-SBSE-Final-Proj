"""S2 tests: fitness, penalty and metrics (spec 3.3-3.5, 3.8)."""

import time
from pathlib import Path

import numpy as np
import pytest

from src.fitness import evaluate, evaluate_batch
from src.instance import Instance, load_instance

INSTANCE_DIR = Path(__file__).parent.parent / "data" / "instances"


@pytest.fixture(params=["ordinary_week", "release_week"])
def inst(request):
    return load_instance(INSTANCE_DIR / f"{request.param}.npz")


def random_schedules(inst, count, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, inst.n_employees + 1, size=(count, inst.n_slots))


# ---------------------------------------------------------------------------
# Hand-computed instance: 2 employees, 8 slots (2 hours x 4 streams).
# ---------------------------------------------------------------------------


def tiny_instance():
    return Instance(
        day=np.array([0, 0, 0, 0, 1, 1, 1, 1]),
        hour=np.zeros(8, dtype=int),
        stream=np.array([0, 1, 2, 3, 0, 1, 2, 3]),
        r=np.array([4, 2, 3, 3, 5, 1, 3, 4]),
        d=np.array([1, 1, 2, 1, 3, 3, 1, 2]),
        wage=np.array([0, 80, 40]),
        skill=np.array([[0, 0, 0, 0], [5, 4, 3, 2], [2, 3, 1, 4]]),
        # employee 2 is off on day 1
        avail=np.array([[True] * 7, [True] * 7, [True, False] + [True] * 5]),
        name="tiny",
        seed=0,
    )


def test_hand_computed_schedule():
    #                slot: 0  1  2  3  4  5  6  7
    result = evaluate([1, 2, 0, 2, 2, 1, 1, 0], tiny_instance())

    # slot  who  skill  r  d  surplus  shortfall  surplus - 3*d*shortfall
    #   0    1     5    4  1     1         0            1
    #   1    2     3    2  1     1         0            1
    #   2    -     0    3  2     0         6          -36
    #   3    2     4    3  1     1         0            1
    #   4    2     2    5  3     0         3          -27
    #   5    1     4    1  3     3         0            3
    #   6    1     3    3  1     0         0            0
    #   7    -     0    4  2     0         8          -48
    assert result["C"] == -105
    assert result["K"] == 3 * 80 + 3 * 40
    assert result["O"] == 0
    assert result["V_double"] == 2  # employee 2 in hour one, employee 1 in hour two
    assert result["V_avail"] == 1  # slot 4: employee 2 on their day off
    assert result["P"] == 2 * 3

    # C_worst = -3 * sum(d * 2r) = -264,  C_best = sum(5 - r) = 15
    assert result["C_norm"] == pytest.approx((-105 + 264) / (15 + 264))
    assert result["K_norm"] == pytest.approx(360 / (8 * 80))
    assert result["O_norm"] == 0
    assert result["f"] == pytest.approx(0.6 * 159 / 279 - 0.3 * 0.5625 - 6)

    assert result["unfilled"] == 2
    assert result["frac_meeting_skill"] == 5 / 8  # slots 0, 1, 3, 5, 6
    assert result["peak_shortfall"] == 3  # d == 3 slots are 4 and 5


def test_hand_computed_overtime():
    # Overtime needs more than 40 slots: 100 slots, 2 employees who can each
    # work 7 days x 12 hours = 84 hours.
    n = 100
    inst = Instance(
        day=np.zeros(n, dtype=int),
        hour=np.zeros(n, dtype=int),
        stream=np.arange(n) % 4,
        r=np.full(n, 3),
        d=np.ones(n, dtype=int),
        wage=np.array([0, 80, 40]),
        skill=np.array([[0] * 4, [3] * 4, [3] * 4]),
        avail=np.ones((3, 7), dtype=bool),
        name="overtime",
        seed=0,
    )
    x = np.array([1] * 50 + [2] * 45 + [0] * 5)
    result = evaluate(x, inst)

    assert result["O"] == (50 - 40) + (45 - 40)
    # O_max: one employee takes 84 hours, the other the remaining 16.
    assert inst.bounds.O_max == 84 - 40
    assert result["O_norm"] == pytest.approx(15 / 44)


# ---------------------------------------------------------------------------
# Properties on the real instances
# ---------------------------------------------------------------------------


def test_all_empty_schedule(inst):
    result = evaluate(np.zeros(inst.n_slots, dtype=int), inst)
    assert result["C_norm"] == 0
    assert result["K_norm"] == 0
    assert result["O_norm"] == 0
    assert result["f"] == 0  # no violations either
    assert result["unfilled"] == inst.n_slots


def test_overtime_bound_on_real_instances(inst):
    # Everyone can work 5 days x 12 = 60 hours, so 336 hours fill five people
    # (20 overtime hours each) plus 36 hours of a sixth.
    assert inst.bounds.O_max == 100


def test_swap_leaves_cost_and_overtime_unchanged(inst):
    # A swap moves people between slots but keeps each person's hour count.
    rng = np.random.default_rng(0)
    for x in random_schedules(inst, 50):
        i, j = rng.choice(inst.n_slots, size=2, replace=False)
        y = x.copy()
        y[i], y[j] = y[j], y[i]
        before, after = evaluate(x, inst), evaluate(y, inst)
        assert (before["K"], before["O"]) == (after["K"], after["O"])


def test_batch_equals_looped_evaluate(inst):
    X = random_schedules(inst, 20)
    X[0] = 0  # include an empty schedule
    X[1] = 1  # and one with heavy overtime
    batch = evaluate_batch(X, inst)
    for p, x in enumerate(X):
        single = evaluate(x, inst)
        for key, value in single.items():
            assert batch[key][p] == value, (p, key)


def test_violations_match_slow_count(inst):
    # Check the vectorized counting against the spec's wording, written as loops.
    for x in random_schedules(inst, 5):
        double = 0
        for row in x.reshape(-1, 4):
            people = [e for e in row if e != 0]
            double += len(people) - len(set(people))
        unavailable = sum(
            1 for i, e in enumerate(x) if e != 0 and not inst.avail[e, inst.day[i]]
        )
        result = evaluate(x, inst)
        assert (result["V_double"], result["V_avail"]) == (double, unavailable)


def test_speed_benchmark(inst):
    """Prints timings (run with pytest -s). No time limit: machines differ."""
    X = random_schedules(inst, 1000)
    inst.bounds  # compute once, outside the timed part

    start = time.perf_counter()
    for x in X:
        evaluate(x, inst)
    single_us = (time.perf_counter() - start) / len(X) * 1e6

    start = time.perf_counter()
    for first in range(0, len(X), 100):  # 100 = default GA population
        evaluate_batch(X[first : first + 100], inst)
    batch_us = (time.perf_counter() - start) / len(X) * 1e6

    print(
        f"\n{inst.name}: evaluate {single_us:.1f} us/schedule, "
        f"evaluate_batch(100) {batch_us:.1f} us/schedule"
    )
