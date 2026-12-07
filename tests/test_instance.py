"""S1 tests: instance generator and loader (spec 3.1)."""

from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from data.generate_instances import INSTANCE_NAMES, make_instance
from src.instance import load_instance

INSTANCE_DIR = Path(__file__).parent.parent / "data" / "instances"
N = 336
E = 20


@pytest.fixture(params=INSTANCE_NAMES)
def inst(request):
    return load_instance(INSTANCE_DIR / f"{request.param}.npz")


def cheapest_first_schedule(inst):
    """Greedy: give each slot to the cheapest person free that day and hour."""
    cheapest_first = sorted(range(1, inst.n_employees + 1), key=lambda e: inst.wage[e])
    x = np.zeros(inst.n_slots, dtype=int)
    busy = set()  # (day, hour, employee) already booked
    for i in range(inst.n_slots):
        day, hour = inst.day[i], inst.hour[i]
        for e in cheapest_first:
            if inst.avail[e, day] and (day, hour, e) not in busy:
                x[i] = e
                busy.add((day, hour, e))
                break
    return x


@pytest.mark.parametrize("name", INSTANCE_NAMES)
def test_generator_is_deterministic(name):
    first, second = make_instance(name), make_instance(name)
    for key in first:
        assert np.array_equal(first[key], second[key]), key


def test_different_seed_gives_different_team():
    a, b = make_instance("ordinary_week", seed=1), make_instance("ordinary_week", seed=2)
    assert not np.array_equal(a["skill"], b["skill"])


def test_saved_file_matches_generator(inst):
    # Fails if someone changes the generator but forgets to regenerate the files.
    fresh = make_instance(inst.name)
    for key, value in fresh.items():
        assert np.array_equal(getattr(inst, key), value), key


def test_shapes_match_schema(inst):
    assert (inst.n_slots, inst.n_employees) == (N, E)
    for field in (inst.day, inst.hour, inst.stream, inst.r, inst.d):
        assert field.shape == (N,)
    assert inst.wage.shape == (E + 1,)
    assert inst.skill.shape == (E + 1, 4)
    assert inst.avail.shape == (E + 1, 7)
    assert inst.avail.dtype == bool


def test_slot_index_formula(inst):
    i = np.arange(N)
    assert np.array_equal(i, (inst.day * 12 + inst.hour) * 4 + inst.stream)


def test_value_ranges(inst):
    assert inst.r.min() >= 1 and inst.r.max() <= 5
    assert set(inst.d) <= {1, 2, 3}
    assert inst.skill[1:].min() >= 1 and inst.skill[1:].max() <= 5


def test_unfilled_row(inst):
    assert inst.wage[0] == 0
    assert np.all(inst.skill[0] == 0)
    assert np.all(inst.avail[0])


def test_team_makeup(inst):
    wages = list(inst.wage[1:])
    assert (wages.count(85), wages.count(65), wages.count(45)) == (6, 8, 6)
    assert np.all((~inst.avail[1:]).sum(axis=1) == 2)  # 2 days off each


def test_demand_calendar():
    # Reshape to (day, hour, stream) to read the calendar directly.
    ordinary = make_instance("ordinary_week")["d"].reshape(7, 12, 4)
    release = make_instance("release_week")["d"].reshape(7, 12, 4)

    expected = np.ones((7, 12, 4), dtype=int)
    expected[[3, 4], 6:] = 2  # Thursday and Friday afternoons
    assert np.array_equal(ordinary, expected)

    expected[4] = 2  # all of release Friday ...
    expected[4, 4:10] = 3  # ... with a peak in hours 4 to 9
    assert np.array_equal(release, expected)


def test_wage_correlates_with_skill(inst):
    mean_skill = inst.skill[1:].mean(axis=1)
    assert np.corrcoef(inst.wage[1:], mean_skill)[0, 1] > 0.5


def test_cheapest_first_schedule_creates_overtime(inst):
    # Saving money piles hours onto the cheap people, so K and O truly conflict.
    x = cheapest_first_schedule(inst)
    hours = np.bincount(x, minlength=inst.n_employees + 1)[1:]
    assert np.maximum(0, hours - 40).sum() > 0


def test_every_hour_can_be_fully_staffed(inst):
    # In each hour, 4 different available people can meet all 4 required skills,
    # so no single hour forces a shortfall on every schedule.
    for first in range(0, inst.n_slots, 4):
        slots = slice(first, first + 4)
        people = np.flatnonzero(inst.avail[1:, inst.day[first]]) + 1
        gap = np.maximum(0, inst.r[slots, None] - inst.skill[people][:, inst.stream[slots]].T)
        # linear_sum_assignment finds the one-person-per-slot choice with least gap
        rows, cols = linear_sum_assignment(gap)
        assert gap[rows, cols].sum() == 0, f"hour starting at slot {first}"
