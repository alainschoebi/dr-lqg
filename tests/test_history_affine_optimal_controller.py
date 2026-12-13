# Pytest
import pytest

# NumPy
import numpy as np

# DR-LQG
from drlqg.distributions import Normal
from drlqg.systems import LinearGaussianSystem
from drlqg.controllers import LQGController, HistoryAffineController

# Random seed
np.random.seed(0)

def test_lqg_equivalent_to_optimal_affine(
        n: int = 7, m: int = 5, p: int = 3, T: int = 10
    ):

    # Build system and initial state distribution
    # Note: the system has positive definite measurement noise covariance
    system = LinearGaussianSystem.random(n, m, p, T, eps=1e-4)
    init_state_distribution = Normal.random(n)

    # LQG controller
    controller_1 = LQGController(system, init_state_distribution)
    cost_1_1 = controller_1.analytical_expected_cost()
    cost_1_2 = HistoryAffineController.analytical_expected_cost(
        controller_1, system, init_state_distribution
    )
    cost_1_3 = controller_1.analytical_expected_cost_via_U_q_vectorization(
        system, init_state_distribution
    )

    # Optimal affine controller (unique since w(t).cov > 0)
    controller_2, cost_2_1 = HistoryAffineController.optimal_for(
        system, init_state_distribution, return_cost=True
    )
    cost_2_2 = controller_2.analytical_expected_cost(
        system, init_state_distribution
    )

    # Assert costs are equal
    assert cost_1_1 == pytest.approx(cost_2_1)
    assert cost_1_1 == pytest.approx(cost_1_2)
    assert cost_1_2 == pytest.approx(cost_1_3)
    assert cost_2_1 == pytest.approx(cost_2_2)

    # Assert controllers are equal
    np.testing.assert_allclose(
        controller_1.U_t_tau, controller_2.U_t_tau, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        controller_1.q_t, controller_2.q_t, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        controller_1.U, controller_2.U, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        controller_1.q, controller_2.q, rtol=1e-5, atol=1e-5
    )

@pytest.mark.slow
def test_lqg_is_equal_to_optimal_affine_random():
    for _ in range(20):
        n, m, p, T = map(lambda x: int(x), np.random.randint(1, 10, size=4))
        test_lqg_equivalent_to_optimal_affine(n, m, p, T)
