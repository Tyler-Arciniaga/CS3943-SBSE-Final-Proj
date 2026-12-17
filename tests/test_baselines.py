"""Tests for the greedy and exact baselines (src/greedy.py, src/exact.py)."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments import run_baselines
from src.exact import solve_exact
from src.fitness import evaluate, evaluate_batch
from src.greedy import run_greedy, slot_values
from src.instance import Instance, load_instance
from src.random_search import draw_feasible

INSTANCE_DIR = Path(__file__).parent.parent / "data" / "instances"


@pytest.fixture(scope="module", params=["ordinary_week", "release_week"])
def inst(request):
    return load_instance(INSTANCE_DIR / f"{request.param}.npz")


def tiny_instance(seed):
    """3 employees and 8 slots (2 hours): small enough to try every schedule."""
    rng = np.random.default_rng(seed)
    skill = np.vstack([np.zeros(4, dtype=int), rng.integers(1, 6, size=(3, 4))])
    avail = np.vstack([np.ones(7, dtype=bool), rng.random((3, 7)) < 0.8])
    return Instance(
        day=np.repeat([0, 1], 4),
        hour=np.zeros(8, dtype=int),
        stream=np.tile([0, 1, 2, 3], 2),
        r=rng.integers(1, 6, size=8),
        d=rng.integers(1, 4, size=8),
        wage=np.array([0, 45, 65, 85]),
        skill=skill,
        avail=avail,
        name="tiny",
        seed=seed,
    )


ALL_TINY_SCHEDULES = np.array(list(product(range(4), repeat=8)))  # 4^8 = 65,536


@pytest.mark.parametrize("threshold", [40, 1])
@pytest.mark.parametrize("seed", range(4))
def test_exact_matches_brute_force(monkeypatch, seed, threshold):
    # Nobody can pass 40 hours in 8 slots, so a threshold of 1 hour is also
    # tried, to check the overtime rule.
    for module in ["fitness", "greedy", "exact"]:
        monkeypatch.setattr(f"src.{module}.OVERTIME_THRESHOLD", threshold)
    tiny = tiny_instance(seed)

    best = evaluate_batch(ALL_TINY_SCHEDULES, tiny)["f"].max()

    assert evaluate(solve_exact(tiny), tiny)["f"] == pytest.approx(best, abs=1e-9)
    assert evaluate(run_greedy(tiny), tiny)["f"] <= best + 1e-9


def test_slot_values_add_up_to_the_fitness(inst):
    rng = np.random.default_rng(0)
    X = draw_feasible(inst, 50, rng)
    X = np.where(rng.random(X.shape) < 0.1, 0, X)  # some unfilled slots too
    m = evaluate_batch(X, inst)
    assert m["O"].max() == 0  # overtime is the one part not in the table

    totals = slot_values(inst)[np.arange(inst.n_slots), X].sum(axis=1)

    np.testing.assert_allclose(totals, m["f"], atol=1e-12)


@pytest.mark.parametrize("solve", [
    solve_exact, run_greedy, lambda inst: run_greedy(inst, hard_first=False)
])  # fmt: skip
def test_schedules_are_valid_and_repeatable(inst, solve):
    x = solve(inst)

    m = evaluate(x, inst)
    assert x.shape == (inst.n_slots,)
    assert m["V_double"] == 0
    assert m["V_avail"] == 0
    np.testing.assert_array_equal(x, solve(inst))


def test_script_writes_a_consistent_table(tmp_path):
    run_baselines.main(["--out", str(tmp_path)])

    table = pd.read_csv(tmp_path / "baselines.csv")
    assert len(table) == 2 * 5  # 2 instances x (3 baselines + 2 GAs)
    assert (table[table["method"] == "exact"]["gap_percent"] == 0).all()
    assert (table[table["method"] != "exact"]["gap_percent"] > 0).all()
    assert (table[table["method"].str.startswith("ga")]["runs"] == 30).all()
