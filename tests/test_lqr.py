# Pytest
import pytest

# NumPy
import numpy as np

# DR-LQG
from drlqg.systems import LTIZeroMeanGaussianSystem
from drlqg.controllers import LQRController
from drlqg.simulation import Simulation

def test_nominal_lqr():
    A = np.array([[0.9, 0.1], [0.2, 0.8]])
    B = np.eye(2)
    C = np.eye(2)
    cov_v = np.zeros((2, 2))
    cov_w = np.zeros((2, 2))
    Q = np.eye(2)
    R = 0.1 * np.eye(2)
    P = np.eye(2)
    T = 3
    x_0 = np.array([2, 1])

    system = LTIZeroMeanGaussianSystem(
        A=A, B=B, C=C,
        Q=Q, P=P, R=R,
        v_cov=cov_v, w_cov=cov_w,
        time_horizon=T
    )

    lqr = LQRController(system)

    simulation = Simulation(system, lqr, x_0)
    J = simulation.run()

    P_0_test = np.array([[1.0778357603, 0.0229796129],
                         [0.0229796129, 1.0594198517]])
    np.testing.assert_almost_equal(lqr.P_t(0), P_0_test)

    J_test = (x_0[None, :] @ lqr.P_t(0) @ x_0).item()
    assert J == pytest.approx(J_test, rel=0.01)

@pytest.mark.slow
def test_noisy_lqr():
    A = np.array([[0.9, 0.1], [0.2, 0.8]])
    B = np.eye(2)
    C = np.eye(2)
    cov_v = 0.01 * np.eye(2)
    cov_w = np.zeros((2, 2))
    Q = np.eye(2)
    R = 0.1 * np.eye(2)
    P = np.eye(2)
    T = 3
    x_0 = np.array([2, 1])

    system = LTIZeroMeanGaussianSystem(
        A=A, B=B, C=C,
        Q=Q, P=P, R=R,
        v_cov=cov_v, w_cov=cov_w,
        time_horizon=T
    )

    lqr = LQRController(system)

    simulation = Simulation(system, lqr, x_0)
    J = simulation.run_n_episodes(1000).average_total_cost

    K_0 = np.array([[0.8238955099, 0.0928531427],
                    [0.1842582226, 0.7311415033]])
    np.testing.assert_almost_equal(lqr.F_t(0), -K_0)

    P_0_test = np.array([[1.0778357603, 0.0229796129],
                         [0.0229796129, 1.0594198517]])
    np.testing.assert_almost_equal(lqr.P_t(0), P_0_test)

    P_t = lqr.P_t
    J_test = float((x_0[None, :] @ P_t(0) @ x_0).item())
    for t in range(0, T):
        J_test += np.trace(P_t(t+1) @ cov_v)
    assert np.abs(J - J_test) < 0.01
