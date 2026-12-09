"""S9 tests: the live demo script runs end to end and logs what it should."""

import numpy as np
import pytest

import demo
from src.run_result import RunResult

RELEASE = demo.ROOT / "data" / "instances" / "release_week.npz"


def test_demo_runs_and_saves_outputs(tmp_path):
    budget = 500  # 10 generations, fast
    ga, baseline = demo.main(["--instance", str(RELEASE), "--seed", "1", "--budget", str(budget),
                              "--pace", "0", "--out", str(tmp_path)])
    assert ga.n_evals == baseline.n_evals == budget  # equal budget, as in the experiments

    log = (tmp_path / "demo_release_week_seed1.txt").read_text().splitlines()
    assert (tmp_path / "demo_release_week_seed1.png").stat().st_size > 0
    header = log.index(demo.HEADER)
    generation_lines = log[header + 1 : header + 1 + budget // demo.POP_SIZE]
    assert [int(line.split()[0]) for line in generation_lines] == list(range(1, 11))
    # Elitism: the best fitness printed never goes down.
    best_f = [float(line.split()[2]) for line in generation_lines]
    assert best_f == sorted(best_f)


def test_demo_is_deterministic(tmp_path):
    args = ["--instance", str(RELEASE), "--budget", "300", "--pace", "0", "--out", str(tmp_path)]
    first, _ = demo.main(args)
    second, _ = demo.main(args)
    assert np.array_equal(first.best_x, second.best_x)


@pytest.mark.parametrize("bad", [["--budget", "8001"], ["--budget", "0"], ["--instance", "missing.npz"]])
def test_demo_rejects_bad_arguments(bad, tmp_path):
    with pytest.raises(SystemExit):
        demo.main(bad + ["--pace", "0", "--out", str(tmp_path)])


def result(best_so_far):
    best_so_far = np.array(best_so_far)
    return RunResult(best_x=np.zeros(1), metrics={}, n_evals=len(best_so_far) * 100,
                     checkpoints=np.arange(1, len(best_so_far) + 1) * 100,
                     best_so_far=best_so_far, mean_f=0.0)


def test_first_lead():
    rival = result([0.2, 0.2, 0.2, 0.2])
    assert demo.first_lead(result([-5, 0.3, 0.1, 0.3]), rival) == 400  # ahead for good only at the end
    assert demo.first_lead(result([0.3, 0.3, 0.3, 0.3]), rival) == 100
    assert demo.first_lead(result([0.3, 0.3, 0.3, 0.1]), rival) is None
