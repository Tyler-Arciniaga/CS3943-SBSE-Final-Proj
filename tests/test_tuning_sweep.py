"""Tests for the population / crossover tuning sweep (experiments/tuning_sweep.py)."""

import pandas as pd

from experiments import tuning_sweep as ts


def test_sweep_runs_every_value_and_compares_with_frozen(tmp_path):
    # Small budget (a multiple of every population size) and 2 seeds, to stay fast.
    ts.main(["--budget", "2000", "--seeds", "2", "--out", str(tmp_path)])

    runs = pd.read_csv(tmp_path / "tuning_sweep.csv")
    stats = pd.read_csv(tmp_path / "tuning_sweep_stats.csv")
    n_values = sum(len(values) for _, values in ts.SWEEPS.values())
    assert len(runs) == n_values * 2
    assert set(runs["seed"]) == {100, 101}  # pilot seeds, never experiment seeds 0-29
    assert len(stats) == n_values
    # Exactly one frozen value per setting, compared with itself: no difference.
    frozen = stats[stats["frozen"]]
    assert sorted(frozen["setting"]) == sorted(ts.SWEEPS)
    assert (frozen["A12_vs_frozen"] == 0.5).all() and (frozen["p_vs_frozen"] == 1.0).all()
