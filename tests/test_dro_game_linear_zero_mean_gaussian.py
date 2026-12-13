# Pytest
import pytest

# NumPy
import numpy as np

# DR-LQG
from drlqg.distributions import Normal
from drlqg.systems import LinearZeroMeanGaussianSystem
from drlqg.controllers import HistoryAffineController
from drlqg.game import DRLinearStationaryZeroMeanGaussianGame

def test_best_disturbances_responses_to_policy(
        n: int = 2, m : int = 3, p: int = 5, T: int = 7,
    ):

    system = LinearZeroMeanGaussianSystem.random(n, m, p, T)
    v_reference = Normal(np.zeros(n), np.diag(np.random.rand(n) + 3))
    w_reference = Normal(np.zeros(p), 2 * np.eye(p))
    r_v_bound = np.random.rand() * 10 + 1
    r_w_bound = np.random.rand() * 10 + 1
    x_0_distribution = Normal(np.zeros(n), np.zeros((n, n)))

    game = DRLinearStationaryZeroMeanGaussianGame(
        system=system,
        x_reference=x_0_distribution,
        v_reference=v_reference,
        w_reference=w_reference,
        r_x_bound=0,
        r_v_bound=r_v_bound,
        r_w_bound=r_w_bound,
    )

    policy = HistoryAffineController.random(n, m, p, T, affine_term=False)
    policy = HistoryAffineController(policy.U_t_tau / 20, policy.q_t / 5)

    x_1, v_1, w_1 = game.best_disturbances_responses_to_policy(
        policy, mode="non_linear_equations"
    )[0]

    x_2, v_2, w_2 = game.best_disturbances_responses_to_policy(
        policy, mode="sdp_dual_tests"
    )[0]

    _, G_1, H_1 = game.compute_policy_P_stationary_matrices(policy)

    # Assert that neither G_1 nor H_1 are zero matrices, which can only happen
    # if U == 0 and G^T H G == 0.
    # This almost never occurs here, since U is randomly generated.
    # This is important because if they are zero, there might be multliple best
    # responses to the policy, and the obtained solutions might not be equal.
    if np.allclose(G_1, 0) or np.allclose(H_1, 0):
        return

    # Check that the disturbances are equal
    np.testing.assert_equal(v_1.mean, v_2.mean) # v.mean = 0
    np.testing.assert_equal(w_1.mean, w_2.mean) # w.mean = 0
    np.testing.assert_allclose(v_1.cov, v_2.cov, rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(w_1.cov, w_2.cov, rtol=5e-3, atol=5e-3)

@pytest.mark.slow
def test_best_disturbances_responses_to_policy_random():
    # Random seed
    np.random.seed(0)
    for _ in range(50):
        n, m, p, T = map(lambda x: int(x), np.random.randint(1, 9, size=4))
        test_best_disturbances_responses_to_policy(n, m, p, T)
