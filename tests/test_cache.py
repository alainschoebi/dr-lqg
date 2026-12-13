# Pytest
import pytest

# NumPy
import numpy as np

# DR-LQG
from drlqg.distributions import Normal
from drlqg.disturbances import StationaryZeroMeanNormalDisturbance
from drlqg.systems import LinearZeroMeanGaussianSystem, LinearSystem, \
    LinearGaussianSystem
from drlqg.controllers import LQGController, LQGZeroMeanController

def test_linear_system_batch_matrices_cache():
    system = LinearZeroMeanGaussianSystem.random(1, 1, 1, 1)
    system._compute_batch_LGH()
    with pytest.raises(Exception): system._compute_batch_LGH()

    system = LinearZeroMeanGaussianSystem.random(3, 2, 4, 5)
    LGHBCQR_1 = system.batch_LGHBCQR
    LGHBCQR_2 = system.batch_LGHBCQR
    assert all(x is y for x, y in zip(LGHBCQR_1, LGHBCQR_2))

    n, m, p, T = 5, 2, 3, 11
    system_1 = LinearSystem(
        A_t=lambda t: np.eye(n), B_t=lambda t: np.ones((n, m)),
        C_t=lambda t: np.ones((p, n)),
        Q_t=lambda t: np.eye(n), P=np.eye(n),
        R_t=lambda t: np.eye(m),
        v_t=lambda t: Normal(np.zeros(n), np.eye(n)),
        w_t=lambda t: Normal(np.zeros(p), np.eye(p)),
        time_horizon=T
    )
    LGHBCQR_1 = system_1.batch_LGHBCQR # instantiate HGLCDQR
    system_2 = LinearSystem.copy_with_disturbances(
        system_1,
        v_t=StationaryZeroMeanNormalDisturbance(
            2 *  np.eye(n), T,
        ),
        w_t=StationaryZeroMeanNormalDisturbance(
            2 * np.eye(p), T,
        ),
    )
    LGHBCQR_2 = system_2.batch_LGHBCQR
    assert all(x is y for x, y in zip(LGHBCQR_1, LGHBCQR_2))

    system_1 = LinearZeroMeanGaussianSystem.random(3, 5, 4, 7)
    LGHBCQR_1 = system_1.batch_LGHBCQR # instantiate HGLCDQR
    system_2 = LinearZeroMeanGaussianSystem.copy_with_disturbances(
        system_1,
        v_t=StationaryZeroMeanNormalDisturbance(
            2 *  np.eye(3), T,
        ),
        w_t=StationaryZeroMeanNormalDisturbance(
            2 * np.eye(4), T,
        ),
    )
    LGHBCQR_2 = system_2.batch_LGHBCQR
    assert all(x is y for x, y in zip(LGHBCQR_1, LGHBCQR_2))

def test_lqg_batch_matrices_cache():
    # Test LQGZeroMeanController
    n, m, p, T = 5, 2, 3, 7
    system = LinearZeroMeanGaussianSystem.random(n, m, p, T)
    x_0_distibution = Normal(np.random.randn(n), 7 * np.eye(n))
    lqg = LQGZeroMeanController(system, x_0_distibution)

    U_1, q_1 = lqg.batch_Uq
    U_2, q_2 = lqg.batch_Uq
    assert U_1 is U_2 and q_1 is q_2

    U_eta_1, q_eta_1 = \
          lqg.batch_Uq_purified_outputs(system)
    U_eta_2, q_eta_2 = \
          lqg.batch_Uq_purified_outputs(system)
    assert U_eta_1 is U_eta_2 and q_eta_1 is q_eta_2

    # Only change system's distrubances
    system_2 = LinearZeroMeanGaussianSystem.copy_with_disturbances(
        system,
        v_t=StationaryZeroMeanNormalDisturbance(
            8 * np.eye(n), T,
        ),
        w_t=StationaryZeroMeanNormalDisturbance(
            2 * np.eye(p), T,
        ),
    )
    x_0_model = np.random.randn(n)
    U_eta_4, q_eta_4 = lqg.batch_Uq_purified_outputs(system)
    U_eta_5, q_eta_5 = lqg.batch_Uq_purified_outputs(system_2)
    assert U_eta_4 is U_eta_5 and q_eta_4 is q_eta_5

    # Test LQGController
    n, m, p, T = 2, 3, 7, 5
    system = LinearGaussianSystem.random(n, m, p, T)
    x_0_distibution = Normal(np.random.randn(n), 7 * np.eye(n))
    lqg = LQGController(system, x_0_distibution)

    U_1, q_1 = lqg.batch_Uq
    U_2, q_2 = lqg.batch_Uq
    assert U_1 is U_2 and q_1 is q_2

    U_eta_1, q_eta_1 = \
          lqg.batch_Uq_purified_outputs(system)
    U_eta_2, q_eta_2 = \
          lqg.batch_Uq_purified_outputs(system)
    assert U_eta_1 is U_eta_2 and q_eta_1 is q_eta_2
