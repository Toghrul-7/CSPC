

import numpy as np
import pytest
from decay import simulate, simulate_loop


def test_starts_at_N0():
    # at time zero, no atoms have decayed yet
    assert simulate(1000, 0.4)[0] == 1000


# TODO 1: test_rejects_negative_rate
def test_rejects_negative_rate():
    # Check that calling simulate with a negative decay rate raises ValueError
    with pytest.raises(ValueError):
        simulate(1000, -0.5)


# TODO 2: test_matches_law
def test_matches_law():
    # Check that the average over many seeds matches N0 * exp(-lam * t)
    N0 = 1000
    lam = 0.4
    dt = 0.05
    steps = 200

    # Run 200 simulations with different seeds and average them
    runs = [simulate(N0, lam, dt=dt, steps=steps, seed=s) for s in range(200)]
    mean_counts = np.mean(runs, axis=0)

    # Analytical decay law
    t = np.arange(steps + 1) * dt
    expected = N0 * np.exp(-lam * t)

    # Compare average simulation results to the exact law with a relative tolerance
    assert mean_counts == pytest.approx(expected, rel=0.05)