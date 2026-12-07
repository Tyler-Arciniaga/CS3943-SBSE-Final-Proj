"""S0 smoke tests: the packages and project modules can be imported."""

import importlib

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "src.instance",
        "src.fitness",
        "src.random_search",
        "src.ga",
        "src.landscape",
        "src.naive_fitness",
    ],
)
def test_project_modules_import(module):
    importlib.import_module(module)


def test_pymoo_pieces_used_by_the_ga_import():
    # The pymoo classes named in spec 3.6.
    from pymoo.algorithms.soo.nonconvex.ga import GA  # noqa: F401
    from pymoo.core.mutation import Mutation  # noqa: F401
    from pymoo.operators.crossover.ux import UniformCrossover  # noqa: F401
    from pymoo.operators.sampling.rnd import IntegerRandomSampling  # noqa: F401
    from pymoo.operators.selection.tournament import TournamentSelection  # noqa: F401
    from pymoo.termination import get_termination

    get_termination("n_eval", 100)
