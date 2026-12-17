"""Tests for the report's tables and figures (experiments/analyze_paper.py)."""

import numpy as np
import pandas as pd
import pytest

from experiments import analyze_paper as ap
from experiments import run_experiments as rx
from src.exact import solve_exact
from src.fitness import evaluate
from src.instance import load_instance

INSTANCE_DIR = ap.ROOT / "data" / "instances"


def test_every_pair_of_methods_is_tested_once():
    assert len(ap.PAIRS) == 6
    assert len({frozenset(pair) for pair in ap.PAIRS}) == 6


def test_improving_moves_on_the_optimum_and_on_a_spoiled_copy():
    inst = load_instance(INSTANCE_DIR / "release_week.npz")
    best = solve_exact(inst)
    spoiled = best.copy()
    spoiled[0] = 0  # empty one slot: putting the person back must be an improving move

    moves = ap.improving_moves(np.array([best, spoiled]), inst)

    assert moves.loc[0, ["improving_swaps", "improving_reassigns", "short_fixable"]].sum() == 0
    assert moves.loc[1, "improving_reassigns"] >= 1
    assert moves.loc[1, "short_fixable"] == 1
    loss = evaluate(best, inst)["f"] - evaluate(spoiled, inst)["f"]
    assert moves.loc[1, "gain_if_fixed"] == pytest.approx(loss)


def test_main_writes_every_output(tmp_path):
    common = ["--budget", "10000", "--seeds", "2"]
    rx.main(common + ["--out", str(tmp_path)])
    rx.main(common + ["--methods", "ga_feasible", "--out", str(tmp_path / "feasible_ga")])
    rx.main(common + ["--methods", "ga_feasible_naive", "--instances", "release_week",
                      "--out", str(tmp_path / "feasible_ablation")])  # fmt: skip

    ap.main(["--results", str(tmp_path)])

    out = tmp_path / "paper"
    assert len(list(out.glob("*.csv"))) == 10
    assert len(list(out.glob("*.png"))) == 4
    assert len(pd.read_csv(out / "stats.csv")) == 2 * 6
    table = pd.read_csv(out / "comparison.csv")
    assert len(table) == 2 * 6  # 4 random methods, greedy and exact, per instance
    assert table["gap_percent"].min() == 0  # nothing beats the optimum
