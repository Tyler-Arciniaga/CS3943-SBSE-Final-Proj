"""S6 tests: statistics and figures (experiments/analyze.py), on small made-up results."""

import numpy as np
import pandas as pd
import pytest

from experiments import analyze as az
from experiments.run_experiments import METRICS

SEEDS = range(5)


def fake_final():
    """5 runs per method per instance. GA > feasible > uniform random, every time."""
    level = {"ga": 0.35, "feasible_random": 0.27, "random": -150.0}
    rows = []
    for instance in ["ordinary_week", "release_week"]:
        for method in az.METHODS:
            for seed in SEEDS:
                row = {"instance": instance, "method": method, "seed": seed,
                       "seconds": 1.0, "mean_f": level[method] - 1}
                row |= {metric: 0.0 for metric in METRICS}
                row["f"] = level[method] + 0.001 * seed
                rows.append(row)
    return pd.DataFrame(rows)


def fake_checkpoints():
    """GA starts invalid (-100) and jumps above the feasible baseline at 300 evals."""
    rows = []
    for instance in ["ordinary_week", "release_week"]:
        for seed in SEEDS:
            for evals in [100, 200, 300, 400]:
                ga = -100.0 if evals < 300 else 0.30 + 0.01 * evals / 100
                curves = {"ga": ga, "feasible_random": 0.27, "random": -150.0}
                for method, best in curves.items():
                    rows.append({"instance": instance, "method": method, "seed": seed,
                                 "evals": evals, "best_so_far": best})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- A12


def test_a12_on_hand_computed_values():
    # Pairs (a, b): 3>1 win, 3>2 win, 2>1 win, 2=2 tie -> (3 + 0.5) / 4
    assert az.a12([3, 2], [1, 2]) == pytest.approx(3.5 / 4)


def test_a12_extremes_and_symmetry():
    assert az.a12([5, 6], [1, 2]) == 1.0
    assert az.a12([1, 2], [5, 6]) == 0.0
    assert az.a12([1, 2], [1, 2]) == 0.5
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=20), rng.normal(size=25)
    assert az.a12(a, b) + az.a12(b, a) == pytest.approx(1.0)


def test_a12_matches_mann_whitney_u():
    # A12 is U divided by the number of pairs, so the two must agree.
    from scipy.stats import mannwhitneyu

    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 5, 30), rng.integers(0, 5, 30)  # integers, so ties happen
    u, _ = mannwhitneyu(a, b, alternative="two-sided")
    assert az.a12(a, b) == pytest.approx(u / (len(a) * len(b)))


def test_effect_size_labels():
    assert az.magnitude(0.5) == "negligible"
    assert az.magnitude(0.6) == "small"
    assert az.magnitude(0.35) == "medium"
    assert az.magnitude(1.0) == "large"
    assert az.magnitude(0.0) == "large"


# ---------------------------------------------------------------- tables


def test_statistical_tests_cover_every_pair_on_every_instance():
    stats = az.statistical_tests(fake_final())

    assert len(stats) == 2 * len(az.PAIRS)
    assert set(zip(stats["method_a"], stats["method_b"])) == set(az.PAIRS)
    assert (stats["A12"] == 1.0).all()  # method A always wins in the fake data
    assert stats["significant"].all()
    assert (stats["p_bonferroni"] == np.minimum(1, stats["p"] * 3)).all()


def test_identical_methods_are_not_significant():
    final = fake_final()
    final.loc[final["method"] == "feasible_random", "f"] = final.loc[
        final["method"] == "ga", "f"
    ].to_numpy()  # feasible now gives exactly the GA's values

    stats = az.statistical_tests(final)
    same = stats[(stats["method_a"] == "ga") & (stats["method_b"] == "feasible_random")]

    assert not same["significant"].any()
    assert (same["A12"] == 0.5).all()


def test_comparison_table_has_every_method_and_correct_means():
    final = fake_final()
    table = az.comparison_table(final)

    assert len(table) == 6
    assert (table["runs"] == len(SEEDS)).all()
    assert list(table["method"][:3]) == az.METHODS  # GA listed first
    ga = table[(table["instance"] == "release_week") & (table["method"] == "ga")].iloc[0]
    assert ga["f_mean"] == pytest.approx(0.352)
    assert ga["f_min"] == pytest.approx(0.35)
    assert ga["mean_f_all"] == pytest.approx(-0.65)


# ---------------------------------------------------------------- convergence


def test_overtake_point_mean_curve():
    curves = az.convergence_curves(fake_checkpoints())
    assert az.overtake_point(curves, "release_week") == 300


def test_overtake_needs_a_lasting_lead():
    evals = [100, 200, 300, 400]
    ahead_then_behind = pd.Series([1.0, 1.0, 0.0, 0.0], index=evals)
    back_and_forth = pd.Series([1.0, 0.0, 1.0, 1.0], index=evals)
    rival = pd.Series([0.5] * 4, index=evals)

    assert az.first_lasting_lead(ahead_then_behind, rival) is None
    assert az.first_lasting_lead(back_and_forth, rival) == 300


def test_overtake_per_seed():
    assert az.overtake_per_seed(fake_checkpoints(), "ordinary_week") == [300] * len(SEEDS)


def test_convergence_curves_mean_over_seeds():
    checkpoints = fake_checkpoints()
    checkpoints.loc[checkpoints["seed"] == 0, "best_so_far"] += 5  # one seed is higher
    curves = az.convergence_curves(checkpoints)
    row = curves[(curves["instance"] == "release_week") & (curves["method"] == "random")
                 & (curves["evals"] == 100)].iloc[0]

    assert row["mean"] == pytest.approx(-150 + 5 / len(SEEDS))


# ---------------------------------------------------------------- end to end


def test_main_writes_every_output(tmp_path):
    fake_final().to_csv(tmp_path / "final_metrics.csv", index=False)
    fake_checkpoints().to_csv(tmp_path / "checkpoints.csv", index=False)

    az.main(["--results", str(tmp_path)])

    for name in ["stats.csv", "comparison_table.csv", "analysis_summary.md",
                 "convergence_ordinary_week.png", "convergence_release_week.png",
                 "final_fitness.png"]:
        assert (tmp_path / name).stat().st_size > 0, name
    summary = (tmp_path / "analysis_summary.md").read_text()
    overtake = pd.read_csv(tmp_path / "overtake.csv").set_index("instance")
    assert overtake.loc["release_week", "mean_curve_ahead_from"] == 300
    assert "| 300 |" in summary
    assert "feasible_random" in summary and "| ga |" in summary
