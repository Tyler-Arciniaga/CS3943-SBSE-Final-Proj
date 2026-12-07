"""Instance generator (spec 3.1).

An "instance" is one concrete problem for the search to solve: the team (wages,
skills, availability) plus the week's work (required skill and demand per slot).

Run from the project root:   python data/generate_instances.py
It writes one .npz file per instance into data/instances/.
"""

from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Config block: every generator parameter lives here.
# ---------------------------------------------------------------------------

# Same seed for both instances, so they share one team and one r.
# 2 is the first seed where every hour can be fully staffed (see DECISIONS.md).
SEED = 2

N_DAYS = 7  # day 0 = Monday
N_HOURS = 12
N_STREAMS = 4  # 0 incident response, 1 support triage, 2 code review, 3 QA

# Team: head count, hourly wage, and inclusive (low, high) skill ranges.
# Better-skilled people cost more, so coverage and cost conflict.
LEVELS = {
    "senior": {"count": 6, "wage": 85, "primary": (4, 5), "other": (2, 4)},
    "mid": {"count": 8, "wage": 65, "primary": (3, 4), "other": (1, 3)},
    "junior": {"count": 6, "wage": 45, "primary": (2, 3), "other": (1, 2)},
}
PRIMARY_STREAM_CHOICES = (1, 2)  # each employee is strong in 1 or 2 streams
DAYS_OFF = 2

# Required skill r: a base level per stream plus a little noise, kept in 1..5.
R_BASE = (4, 2, 3, 3)
R_NOISE = (-1, 0, 1)
R_NOISE_PROBS = (0.2, 0.6, 0.2)

# Demand multiplier d (deadline pressure): 1 normal, 2 sprint end, 3 release peak.
THURSDAY, FRIDAY = 3, 4
SPRINT_END_HOURS = range(6, 12)  # hours 6..11 on Thursday and Friday
RELEASE_PEAK_HOURS = range(4, 10)  # hours 4..9 on release Friday

INSTANCE_NAMES = ("ordinary_week", "release_week")
OUT_DIR = Path(__file__).parent / "instances"


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


def make_slots():
    """Return (day, hour, stream) for every slot.

    The order matches the slot index i = (day * 12 + hour) * 4 + stream.
    """
    day, hour, stream = np.indices((N_DAYS, N_HOURS, N_STREAMS))
    return day.ravel(), hour.ravel(), stream.ravel()


def make_team(rng):
    """Return (wage, skill, avail). Row 0 is the "unfilled" placeholder."""
    n_employees = sum(level["count"] for level in LEVELS.values())
    wage = np.zeros(n_employees + 1, dtype=np.int64)
    skill = np.zeros((n_employees + 1, N_STREAMS), dtype=np.int64)
    avail = np.ones((n_employees + 1, N_DAYS), dtype=bool)

    e = 1  # employee IDs start at 1: seniors first, then mids, then juniors
    for level in LEVELS.values():
        for _ in range(level["count"]):
            wage[e] = level["wage"]

            # Weaker skill everywhere, then overwrite the primary streams.
            low, high = level["other"]
            skill[e] = rng.integers(low, high + 1, size=N_STREAMS)

            n_primary = rng.choice(PRIMARY_STREAM_CHOICES)
            primary = rng.choice(N_STREAMS, size=n_primary, replace=False)
            low, high = level["primary"]
            skill[e, primary] = rng.integers(low, high + 1, size=n_primary)

            days_off = rng.choice(N_DAYS, size=DAYS_OFF, replace=False)
            avail[e, days_off] = False
            e += 1

    return wage, skill, avail


def make_required_skill(rng, stream):
    """Required skill r per slot: stream base plus noise, clipped to 1..5."""
    noise = rng.choice(R_NOISE, size=len(stream), p=R_NOISE_PROBS)
    return np.clip(np.array(R_BASE)[stream] + noise, 1, 5)


def make_demand(name, day, hour):
    """Demand multiplier d per slot. Not random: it is the release calendar."""
    d = np.ones(len(day), dtype=np.int64)
    sprint_days = (day == THURSDAY) | (day == FRIDAY)
    d[sprint_days & np.isin(hour, SPRINT_END_HOURS)] = 2

    if name == "release_week":
        d[day == FRIDAY] = 2
        d[(day == FRIDAY) & np.isin(hour, RELEASE_PEAK_HOURS)] = 3

    return d


def make_instance(name, seed=SEED):
    """Build one instance as a dict of arrays (the .npz schema)."""
    if name not in INSTANCE_NAMES:
        raise ValueError(f"unknown instance name: {name}")

    rng = np.random.default_rng(seed)  # all randomness comes from this seed
    day, hour, stream = make_slots()
    wage, skill, avail = make_team(rng)
    r = make_required_skill(rng, stream)
    d = make_demand(name, day, hour)

    return {
        "day": day,
        "hour": hour,
        "stream": stream,
        "r": r,
        "d": d,
        "wage": wage,
        "skill": skill,
        "avail": avail,
        "name": name,
        "seed": seed,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in INSTANCE_NAMES:
        path = OUT_DIR / f"{name}.npz"
        np.savez(path, **make_instance(name))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
