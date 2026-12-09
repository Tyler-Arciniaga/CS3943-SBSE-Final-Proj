"""S8 tests: shortfall bookkeeping, the fitness exchange rate and the report script."""

import numpy as np
import pandas as pd
import pytest

from experiments import analyze_instances as ai
from experiments import run_experiments as rx
from src.fitness import evaluate
from tests.test_fitness import tiny_instance


def test_shortfall_per_slot_hand_computed():
    #                     slot: 0  1  2  3  4  5  6  7
    x = np.array([1, 2, 0, 2, 2, 1, 1, 0])
    # skill:   5 3 - 4 2 4 3 -   required: 4 2 3 3 5 1 3 4   (same as test_fitness.py)
    # shortfall: 0 0 6 0 3 0 0 8  (empty slots count 2r)
    assert ai.shortfall_per_slot(x, tiny_instance()).tolist() == [0, 0, 6, 0, 3, 0, 0, 8]


def test_shortfall_matches_coverage_term():
    # C = sum(surplus) - 3 * sum(d * shortfall); check the shortfall part against evaluate.
    inst = tiny_instance()
    x = np.array([1, 2, 0, 2, 2, 1, 1, 0])
    short = ai.shortfall_per_slot(x, inst)
    skill = inst.skill[x, inst.stream]
    surplus = np.where(x == 0, 0, np.maximum(0, skill - inst.r))
    assert surplus.sum() - 3 * (inst.d * short).sum() == evaluate(x, inst)["C"]


def test_shortfall_slots_table():
    table = ai.shortfall_slots({0: np.array([1, 2, 0, 2, 2, 1, 1, 0])}, tiny_instance())
    assert table["slot"].tolist() == [2, 4, 7]
    assert table["shortfall"].sum() == 17


def test_exchange_rate_matches_fitness():
    # Adding dollars_per_coverage_point dollars of wages and one coverage point
    # must leave f unchanged: check with the weights directly.
    inst = tiny_instance()
    b = inst.bounds
    rate = ai.dollars_per_coverage_point(inst)
    gain = 0.6 * 1 / (b.C_best - b.C_worst)
    loss = 0.3 * rate / b.K_max
    assert gain == pytest.approx(loss)


def test_best_fix_reports_true_change_in_f():
    inst = tiny_instance()
    x = np.array([2, 2, 0, 2, 2, 1, 1, 0])  # slot 0 (r=4) held by employee 2 (skill 2)
    employee, delta = ai.best_fix(x, inst, 0)
    assert employee == 1  # the only one with incident skill >= 4
    fixed = x.copy()
    fixed[0] = 1
    assert delta == pytest.approx(evaluate(fixed, inst)["f"] - evaluate(x, inst)["f"])


def test_main_writes_every_output(tmp_path):
    common = ["--budget", "200", "--seeds", "2", "--methods", "ga", "--out", str(tmp_path)]
    rx.main(common)  # both instances, GA only
    ai.main(["--results", str(tmp_path)])

    for name in ["shortfall_slots.csv", "shortfall_by_demand.csv", "shortfall_by_demand.png",
                 "small_budget.csv", "instance_analysis.md"]:
        assert (tmp_path / name).stat().st_size > 0, name
    by_demand = pd.read_csv(tmp_path / "shortfall_by_demand.csv")
    assert set(by_demand["instance"]) == set(ai.INSTANCES)
    assert (by_demand["share_short"].between(0, 1)).all()


def test_small_budget_table_reads_checkpoints_by_seed():
    # Two seeds, one budget. GA beats feasible on seed 0 only; GA seed 1 is invalid.
    rows = [
        ("ga", 0, 0.30), ("feasible_random", 0, 0.25),
        ("ga", 1, -2.0), ("feasible_random", 1, 0.26),
    ]  # fmt: skip
    checkpoints = pd.DataFrame(
        [("release_week", m, s, 4000, f) for m, s, f in rows],
        columns=["instance", "method", "seed", "evals", "best_so_far"],
    )
    table = ai.small_budget_table(checkpoints, budgets=[4000, 8000])
    assert len(table) == 1  # 8000 is not in the checkpoints, ordinary_week has no data
    row = table.iloc[0]
    assert (row.ga_ahead_runs, row.ga_valid_runs, row.runs) == (1, 1, 2)
    assert row.ga_mean == pytest.approx(-0.85)
    assert row.feasible_mean == pytest.approx(0.255)
