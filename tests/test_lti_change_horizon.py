# Pytest
import pytest

# NumPy
import numpy as np

# DR-LQG
from drlqg import InfiniteTimeHorizon
from drlqg.systems import LTIZeroMeanGaussianSystem
from drlqg.examples.pendulum import LinearizedInvertedPendulum

def test_lti_change_horizon():

    # Finite horizon system
    system = LTIZeroMeanGaussianSystem.random(3, 2, 5, 5)

    with pytest.raises(ValueError):
        system.change_horizon(3)

    system._LinearSystem__P = system.Q

    system.change_horizon(23)
    assert system.time_horizon == 23

    system.change_horizon(123)
    assert system.T == 123

    system.change_horizon(2)
    assert system.time_horizon == 2

    # Infinite horizon system
    system = LinearizedInvertedPendulum()

    assert system.is_infinite_horizon
    assert np.isinf(system.time_horizon)

    with pytest.raises(ValueError):
        system.P

    system.change_horizon(5)
    assert system.T == 5
    assert system.P is system.Q

    with pytest.raises(ValueError):
       system.change_horizon(InfiniteTimeHorizon)
