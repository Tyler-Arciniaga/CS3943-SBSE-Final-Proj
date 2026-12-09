"""S7 tests: swap sampling, naive fitness, ablation and the landscape script."""

import numpy as np
import pandas as pd
import pytest

from experiments import analyze_landscape as al
from experiments import run_experiments as rx
from src.fitness import evaluate, evaluate_batch
from src.ga import run_ga
from src.landscape import swap_effects, swap_neighbours
from src.naive_fitness import evaluate_naive_batch
from tests.test_fitness import tiny_instance

RELEASE = rx.ROOT / "data" / "instances" / "release_week.npz"


@pytest.fixture(scope="module")
def inst():
    return rx.load_instance(RELEASE)


# ---------------------------------------------------------------- naive fitness


def test_naive_fitness_hand_computed():
    #                slot: 0  1  2  3  4  5  6  7
    x = np.array([[1, 2, 0, 2, 2, 1, 1, 0]])
    result = evaluate_naive_batch(x, tiny_instance())

    # skill s:  5  3  0  4  2  4  3  0   (empty slots count as skill 0)
    # required: 4  2  3  3  5  1  3  4
    # s - r:    1  1 -3  1 -3  3  0 -4   -> C = -4
    # C_worst = -sum(r) = -25, C_best = sum(5 - r) = 15
    assert result["C"][0] == -4
    assert result["C_norm"][0] == pytest.approx(21 / 40)
    # K_norm = 360 / 640 and P = 6, the same as in the real fitness (test_fitness.py)
    assert result["f"][0] == pytest.approx(0.6 * 21 / 40 - 0.3 * 0.5625 - 6)


def test_naive_fitness_ignores_demand():
    # The same shortfall costs the naive score the same at a peak slot (d = 3)
    # as at a normal slot (d = 1); the real fitness punishes the peak one more.
    tiny = tiny_instance()
    base = np.array([1, 2, 1, 2, 1, 2, 1, 2])
    normal = base.copy()
    normal[6] = 0  # slot 6: r = 3, d = 1
    peak = base.copy()
    peak[4] = 0  # slot 4: r = 5, d = 3
    naive = evaluate_naive_batch(np.array([base, normal, peak]), tiny)["C"]
    real = evaluate_batch(np.array([base, normal, peak]), tiny)["C"]

    # naive: losing the person drops C by their skill (3 at slot 6, 5 at slot 4)
    assert naive[0] - naive[1] == 3 and naive[0] - naive[2] == 5
    # real: (2r) * 3 * d shortfall, minus the lost surplus: 18 vs 90
    assert real[0] - real[1] == 18 and real[0] - real[2] == 90


def test_empty_schedule_has_naive_c_norm_zero(inst):
    empty = np.zeros((1, inst.n_slots), dtype=int)
    assert evaluate_naive_batch(empty, inst)["C_norm"][0] == 0


def test_ga_with_naive_fitness_reports_real_metrics(inst):
    result = run_ga(inst, 200, seed=0, fitness=evaluate_naive_batch)
    real = evaluate(result.best_x, inst)
    naive_f = evaluate_naive_batch(result.best_x[None, :], inst)["f"][0]

    assert result.metrics == real  # final metrics use the real fitness
    assert result.best_so_far[-1] == pytest.approx(naive_f)  # the search used the naive one


# ---------------------------------------------------------------- swaps


def test_swap_neighbours_are_one_swap_away(inst):
    rng = np.random.default_rng(0)
    starts = rng.integers(0, inst.n_employees + 1, size=(5, inst.n_slots))
    which, Y = swap_neighbours(starts, 500, np.random.default_rng(1))

    for k in range(500):
        start = starts[which[k]]
        assert np.sum(Y[k] != start) in (0, 2)  # 0 when both slots held the same ID
        np.testing.assert_array_equal(np.sort(Y[k]), np.sort(start))  # same people


def test_swap_effects_fractions_add_up(inst):
    starts = np.random.default_rng(0).integers(0, inst.n_employees + 1, size=(5, inst.n_slots))
    effects = swap_effects(starts, inst, 2000, np.random.default_rng(1))

    assert effects["equal"] + effects["better"] + effects["worse"] == pytest.approx(1)
    assert effects["no_op"] <= effects["equal"]
    assert effects["mean_change_when_worse"] < 0


def test_swap_effects_constant_fitness_is_one_big_plateau(inst):
    def flat(X, inst):
        return {"f": np.zeros(len(X))}

    starts = np.zeros((2, inst.n_slots), dtype=int)
    effects = swap_effects(starts, inst, 100, np.random.default_rng(0), fitness=flat)
    assert effects["equal"] == 1 and effects["no_op"] == 1


def test_swap_effects_is_deterministic(inst):
    starts = np.random.default_rng(0).integers(0, inst.n_employees + 1, size=(3, inst.n_slots))
    first = swap_effects(starts, inst, 500, np.random.default_rng(7))
    again = swap_effects(starts, inst, 500, np.random.default_rng(7))
    assert first == again


# ---------------------------------------------------------------- tables


def test_ablation_a12_means_ga_is_better_for_both_directions():
    rows = []
    for seed in range(5):
        for method, k, c in [("ga", 100, 10), ("ga_naive", 200, 5)]:
            row = {"instance": "x", "method": method, "seed": seed}
            row |= {metric: 0.0 for metric in al.ABLATION_METRICS}
            row |= {"K": k + seed, "C": c + seed / 10}
            rows.append(row)
    table = al.ablation_table(pd.DataFrame(rows)).set_index("metric")

    assert table.loc["K", "A12_ga_better"] == 1.0  # lower cost counts as better
    assert table.loc["C", "A12_ga_better"] == 1.0  # higher coverage counts as better
    assert table.loc["peak_shortfall", "p"] == 1.0  # all equal: nothing to test
    assert table.loc["peak_shortfall", "A12_ga_better"] == 0.5


def test_cost_coverage_rho():
    final = pd.DataFrame({"instance": "x", "method": "ga", "K": [1, 2, 3, 4], "C": [5, 6, 8, 9]})
    assert al.cost_coverage_table(final)["rho"].iloc[0] == pytest.approx(1.0)


# ---------------------------------------------------------------- end to end


def test_main_writes_every_output(tmp_path):
    common = ["--budget", "200", "--seeds", "3", "--instances", "release_week"]
    rx.main(common + ["--out", str(tmp_path)])
    rx.main(common + ["--methods", "ga_naive", "--out", str(tmp_path / "ablation")])

    al.main(["--results", str(tmp_path), "--swaps", "300"])

    for name in ["landscape_plateau.csv", "cost_coverage.csv", "cost_vs_coverage.png",
                 "ablation_table.csv", "ablation.png", "landscape_summary.md"]:
        assert (tmp_path / name).stat().st_size > 0, name
    plateaus = pd.read_csv(tmp_path / "landscape_plateau.csv")
    assert len(plateaus) == 4  # four kinds of start schedule, one instance
    ablation = pd.read_csv(tmp_path / "ablation_table.csv")
    assert set(ablation["metric"]) == set(al.ABLATION_METRICS)
