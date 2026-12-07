"""Instance loader (spec 3.1)."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from src.fitness import compute_bounds


@dataclass(frozen=True)
class Instance:
    """One staffing problem. N = number of slots, E = number of employees.

    Employee IDs are 1..E; ID 0 means "unfilled". The per-employee arrays have
    E+1 rows so a schedule x can index them directly, e.g. wage[x].
    """

    day: np.ndarray  # (N,) 0..6
    hour: np.ndarray  # (N,) 0..11
    stream: np.ndarray  # (N,) 0..3
    r: np.ndarray  # (N,) required skill, 1..5
    d: np.ndarray  # (N,) demand multiplier, 1..3
    wage: np.ndarray  # (E+1,) hourly wage, wage[0] = 0
    skill: np.ndarray  # (E+1, 4) skill per stream, skill[0] = 0
    avail: np.ndarray  # (E+1, 7) bool, avail[0] = all True
    name: str
    seed: int

    @property
    def n_slots(self):
        return len(self.r)

    @property
    def n_employees(self):
        return len(self.wage) - 1  # row 0 is not an employee

    @cached_property
    def bounds(self):
        """Normalization bounds, computed on first use and then remembered."""
        return compute_bounds(self)


def load_instance(path):
    """Load a .npz instance file written by data/generate_instances.py."""
    with np.load(path) as data:
        fields = {key: data[key] for key in data.files}
    fields["name"] = str(fields["name"])
    fields["seed"] = int(fields["seed"])
    return Instance(**fields)
