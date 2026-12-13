# Pytest
import pytest

# NumPy
import numpy as np
from numpy.typing import NDArray

# DR-LQG
from drlqg.systems import LinearSystem, LinearZeroMeanGaussianSystem
from drlqg.controllers import OpenLoopController, LQGController
from drlqg.simulation import Simulation
from drlqg.distributions import Dirac, Normal

# Random seed
np.random.seed(0)

def assert_allclose_weigthed_by_A_cumulative_norm(
        x_1: NDArray, x_2: NDArray, A_t: NDArray,
        rtol: float = 1e-7, atol: float = 1e-8
    ) -> bool:
    if x_1.shape != x_2.shape:
        raise ValueError("The arrays `x_1` and `x_2` must have the same shape.")

    if not len(x_1) in [len(A_t), len(A_t) + 1]:
        raise ValueError(
            "The length of `x_1` and `x_2` must be equal to `T` or `T+1` " + \
            "where `T` is the length of `A_t`."
        )

    A_norms = np.linalg.norm(A_t, axis=(1, 2), ord=2) # (T,)
    A_cum_norms = np.cumprod(A_norms) # (T,)
    A_cum_norms = np.maximum(A_cum_norms, 1e-10)

    if np.any(A_cum_norms > 1e14):
        raise ValueError(
            "The cumulative norms of `A_t` are too large. " + \
            "This may cause numerical instability."
        )

    if len(x_1) == len(A_t) + 1:
        A_cum_norms = np.concatenate([[1], A_cum_norms]) # (T+1,)

    np.testing.assert_allclose(
        x_1 / A_cum_norms[:, None],
        x_2 / A_cum_norms[:, None],
        rtol=rtol,
        atol=atol,
    )

def test_batch_representation():
    T = 13
    n = 2
    m = 5
    p = 4

    # Random system and initial state
    system = LinearZeroMeanGaussianSystem.random(n, m, p, T, stable_A_t=False)
    x_0 = np.random.randn(n)
    L, G, H, B, C, Q, R = system.batch_LGHBCQR

    controller = LQGController(system, Normal(x_0, np.eye(n)))
    episode = Simulation(system, controller, x_0).run_episode()

    # Extract variables from episode
    x = episode.states.flatten()
    u = episode.control_inputs.flatten()
    v = episode.disturbances.flatten()
    w = episode.observations.flatten() - C @ episode.states.flatten()
    y = episode.observations.flatten()
    J = episode.total_cost

    # Dynamics check
    x_test = H @ u + G @ v + L @ x_0
    assert_allclose_weigthed_by_A_cumulative_norm(
        x.reshape(T+1, n), x_test.reshape(T+1, n), system.A_t_array()
    )

    # Cost check
    J_test = x.T @ Q @ x + u.T @ R @ u
    assert abs(J_test - J) / J < 1e-10

    # Purified outputs check
    x_model = H @ u + L @ x_0
    y_model = C @ x_model
    eta = y - y_model
    eta_test = C @ G @ v + w
    assert_allclose_weigthed_by_A_cumulative_norm(
        eta.reshape(T, p), eta_test.reshape(T, p), system.A_t_array()
    )

def test_batch_representation_with_diracs():
    T = 15
    n = 7
    m = 5
    p = 9

    A_t = [np.random.rand(n, n) for t in range(T)]
    B_t = [np.random.rand(n, m) for t in range(T)]
    C_t = [np.random.rand(p, n) for t in range(T)]
    Q_t = [np.random.rand(n, n) for t in range(T)]
    P = np.random.rand(n, n)
    R_t = [np.random.rand(m, m) for t in range(T)]
    v = np.array([np.random.rand(n) for t in range(T)])
    v_t = [Dirac(v[t]) for t in range(T)]
    w = np.array([np.random.rand(p) for t in range(T)])
    w_t = [Dirac(w[t]) for t in range(T)]

    u = np.array([np.random.rand(m) for t in range(T)])

    x_0 = np.random.randn(n)

    system = LinearSystem.from_lists(
        A_t=A_t, B_t=B_t, C_t=C_t,
        Q_t=Q_t, P=P, R_t=R_t, v_t=v_t, w_t=w_t,
        time_horizon=T
    )
    controller = OpenLoopController(u)

    episode = Simulation(system, controller, x_0).run_episode()

    L, G, H, B, C, Q, R = system.batch_LGHBCQR

    u, v, w = u.flatten(), v.flatten(), w.flatten()

    # Dynamics check
    x = H @ u + G @ v + L @ x_0
    assert_allclose_weigthed_by_A_cumulative_norm(
        episode.states, x.reshape(T+1, n), system.A_t_array()
    )

    # Observation check
    y = C @ x + w
    assert_allclose_weigthed_by_A_cumulative_norm(
        episode.observations, y.reshape(T, p), system.A_t_array()
    )

    # Cost check
    J = x.T @ Q @ x + u.T @ R @ u
    assert abs(J - episode.total_cost) / episode.total_cost < 1e-10

@pytest.mark.slow
def test_batch_representation_random():
    for _ in range(1000):
        test_batch_representation()
        test_batch_representation_with_diracs()
