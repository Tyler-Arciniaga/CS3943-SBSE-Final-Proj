"""Tests for the weight sweep (experiments/weight_sweep.py) and the weights option."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments import weight_sweep
from src.exact import solve_exact
from src.fitness import WEIGHTS, evaluate, evaluate_batch
from src.greedy import run_greedy, slot_values
from src.instance import load_instance
from src.random_search import draw_feasible, draw_uniform

INSTANCE_DIR = Path(__file__).parent.parent / "data" / "instances"


@pytest.fixture(scope="module")
def inst():
    return load_instance(INSTANCE_DIR / "release_week.npz")


def test_the_splits_keep_the_overtime_weight_and_include_ours():
    assert WEIGHTS == (0.6, 0.3, 0.1)
    assert WEIGHTS in weight_sweep.SPLITS
    for weights in weight_sweep.SPLITS:
        assert sum(weights) == pytest.approx(1)
        assert weights[2] == 0.1


def test_weights_change_f_and_nothing_else(inst):
    X = draw_uniform(inst, 50, np.random.default_rng(0))
    ours, other = evaluate_batch(X, inst), evaluate_batch(X, inst, (0.2, 0.7, 0.1))

    for key in ours:
        if key != "f":
            np.testing.assert_array_equal(ours[key], other[key])
    expected = (
        0.2 * ours["C_norm"] - 0.7 * ours["K_norm"] - 0.1 * ours["O_norm"] - ours["P"]
    )
    np.testing.assert_allclose(other["f"], expected)


@pytest.mark.parametrize("weights", weight_sweep.SPLITS)
def test_baselines_use_the_weights(inst, weights):
    X = draw_feasible(inst, 20, np.random.default_rng(0))
    f = evaluate_batch(X, inst, weights)["f"]
    totals = slot_values(inst, weights)[np.arange(inst.n_slots), X].sum(axis=1)
    np.testing.assert_allclose(totals, f, atol=1e-12)

    # The optimum for these weights beats every other schedule at hand, including
    # the schedule that is optimal for our own weights.
    best = evaluate(solve_exact(inst, weights), inst, weights)["f"]
    assert (
        best >= evaluate(run_greedy(inst, weights=weights), inst, weights)["f"] - 1e-9
    )
    assert best >= evaluate(solve_exact(inst), inst, weights)["f"] - 1e-9
    assert best >= f.max()


def test_small_sweep_writes_every_output(tmp_path):
    weight_sweep.main(["--budget", "500", "--seeds", "2", "--out", str(tmp_path)])

    runs = pd.read_csv(tmp_path / "weight_sweep.csv")
    table = pd.read_csv(tmp_path / "weight_sweep_summary.csv")
    assert len(runs) == 2 * 7 * (
        1 + 1 + 2
    )  # instances x splits x (exact, greedy, 2 GA runs)
    assert len(table) == 2 * 7 * 3
    assert (runs[runs["method"] == "exact"]["gap"] == 0).all()
    assert (tmp_path / "weight_sweep.png").stat().st_size > 0
