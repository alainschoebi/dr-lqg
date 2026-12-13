# Pytest
import pytest

# NumPy
import numpy as np

# DR-LQG
from drlqg.distributions import Distribution, Dirac, Normal
from drlqg.disturbances.disturbances import Disturbance, StationaryDisturbance, \
    NormalDisturbance, StationaryNormalDisturbance, \
    ZeroMeanNormalDisturbance, StationaryZeroMeanNormalDisturbance

def test_disturbance():

    with pytest.raises(Exception):
        Disturbance(lambda t: "cat", 3)

    with pytest.raises(Exception):
        Disturbance(lambda t: np.zeros(7), 3)

    with pytest.raises(Exception):
        Disturbance(lambda t: Normal(), "cat")

    with pytest.raises(Exception):
        Disturbance(lambda t: Normal(), -3)

    with pytest.raises(Exception):
        Disturbance(lambda t: Normal(), 0)

    d = Disturbance(lambda t: Dirac(6 + t**2), np.inf)

    assert d.time_horizon == np.inf

    with pytest.raises(Exception):
        d.T

    with pytest.raises(Exception):
        len(d)

    d = Disturbance(lambda t: Dirac(6 + t**2), 3)
    assert d.T == 3
    assert len(d) == 3

    assert np.all(d(2).mean == np.array([10, 10, 10]))

    with pytest.raises(Exception):
        d(3)

    with pytest.raises(Exception):
        d(9)

    # Note: only in this case the d(t) are not being constructed again
    dd = Dirac(np.array([10, 10, 10]))
    d = Disturbance(lambda t: dd, 30)
    assert d(2) is d[2]

    d = Disturbance(lambda t: Normal(1, 2), 30)
    assert not d(29).scalar
    assert d(29).dim == 1
    assert d(29).cov.shape == (1, 1)
    assert np.all(d(29).mean == np.array([1]))
    assert np.all(d(29).cov == np.array([[2]]))

def test_stationary_disturbance():

    with pytest.raises(Exception):
        StationaryDisturbance(lambda t: Normal(2, 8), 3)

    d = StationaryDisturbance(Normal(1, 8), np.inf)
    assert np.all(d(2).mean == np.array([1]))

    d(999999)

    assert d[0] == d.p
    assert d(0) == d.p

def test_normal_disturbance():

    with pytest.raises(Exception):
        NormalDisturbance(object(), 3)

    with pytest.raises(Exception):
        NormalDisturbance(Normal(1, 2), 3)

    NormalDisturbance(
        lambda t: Normal(np.array([t, t, -t]), np.diag([t, t**2, t + 3])),
        30
    )

def test_stationary_normal_disturbance():

    with pytest.raises(Exception):
        StationaryNormalDisturbance(lambda t: Normal(0,0), 3)

    d = StationaryNormalDisturbance(Normal(1, 2), 3)
    with pytest.raises(Exception):
        d(3)

def test_zero_mean_normal_disturbance():

    with pytest.raises(Exception):
       ZeroMeanNormalDisturbance(Normal(0, 2), 3)

    with pytest.raises(Exception):
        ZeroMeanNormalDisturbance(lambda t: Normal(0, 2), 3)

    with pytest.raises(Exception):
        ZeroMeanNormalDisturbance(p_t=lambda t: Normal(1, 2), time_horizon=3)

    ZeroMeanNormalDisturbance(p_t=lambda t: Normal(0, 2), time_horizon=3)

    with pytest.raises(Exception):
        ZeroMeanNormalDisturbance(lambda t: -7, 3)

    with pytest.raises(Exception):
        ZeroMeanNormalDisturbance(lambda t: -7+t, 3)

    with pytest.raises(Exception):
        ZeroMeanNormalDisturbance(np.eye(7), 3)

    ZeroMeanNormalDisturbance(lambda t: t**2 + t, 5)
    ZeroMeanNormalDisturbance(lambda t: np.eye(3) * t, 5)
    ZeroMeanNormalDisturbance(lambda t: np.eye(t+1), 5) # varying dimension

def test_stationary_zero_mean_normal_disturbance():

    with pytest.raises(Exception):
        StationaryZeroMeanNormalDisturbance(Normal(0, 2), 3)

    with pytest.raises(Exception):
        StationaryZeroMeanNormalDisturbance(lambda t: Normal(0, 2), 3)

    with pytest.raises(Exception):
        StationaryZeroMeanNormalDisturbance(p=lambda t: Normal(1, 2),
                                            time_horizon=3)

    StationaryZeroMeanNormalDisturbance(p=Normal(0, 2), time_horizon=3)

    StationaryZeroMeanNormalDisturbance(8, 3)
    StationaryZeroMeanNormalDisturbance(
        (lambda x: x @ x.T)(np.random.randn(5, 5)), 3
    )
