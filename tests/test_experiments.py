"""S5 tests: the experiment runner (spec 3.7). Tiny budgets, written to a temp folder."""

import json

import numpy as np
import pandas as pd
import pytest

from experiments import run_experiments as rx

ARGS = ["--budget", "200", "--seeds", "3", "--instances", "release_week"]


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    rx.main(ARGS + ["--out", str(out)])
    return out


def test_every_method_has_every_seed_with_the_same_budget(out):
    final = pd.read_csv(out / "final_metrics.csv")

    assert final.groupby("method").size().to_dict() == {m: 3 for m in rx.METHODS}
    assert sorted(final["seed"].unique()) == [0, 1, 2]
    assert (final["n_evals"] == 200).all()


def test_checkpoints_match_final_metrics(out):
    final = pd.read_csv(out / "final_metrics.csv")
    checkpoints = pd.read_csv(out / "checkpoints.csv")

    assert len(checkpoints) == len(final) * 2  # checkpoints at 100 and 200 evaluations
    last = checkpoints[checkpoints["evals"] == 200].merge(final, on=["instance", "method", "seed"])
    np.testing.assert_allclose(last["best_so_far"], last["f"])


def test_saved_runs_reproduce_a_direct_call(out):
    # The saved result is the same as calling the method directly with that seed.
    inst = rx.load_instance(rx.ROOT / "data" / "instances" / "release_week.npz")
    direct = rx.run_ga(inst, 200, seed=1)
    schedules = np.load(out / "best_schedules.npz")

    np.testing.assert_array_equal(schedules["release_week/ga/1"], direct.best_x)


def test_finished_runs_are_skipped_on_resume(out, monkeypatch):
    calls = []
    monkeypatch.setattr(rx, "do_run", lambda *a: calls.append(a))

    rx.main(ARGS + ["--out", str(out)])

    assert calls == []  # everything was already saved


def test_a_missing_run_is_redone(out):
    path = rx.run_file(out, "release_week", "random", 2)
    before = json.loads(path.read_text())
    path.unlink()  # as if the script was stopped before this run finished

    rx.main(ARGS + ["--out", str(out)])

    after = json.loads(path.read_text())
    assert after["best_x"] == before["best_x"]  # same seed, same result


def test_a_different_budget_is_refused(out):
    with pytest.raises(ValueError, match="budget"):
        rx.main(["--budget", "300", "--seeds", "3", "--instances", "release_week", "--out", str(out)])


def test_missing_runs_fail_the_count_check(out):
    final = pd.read_csv(out / "final_metrics.csv")

    with pytest.raises(AssertionError):
        rx.check_counts(final.iloc[1:], ["release_week"], list(rx.METHODS), 3)
