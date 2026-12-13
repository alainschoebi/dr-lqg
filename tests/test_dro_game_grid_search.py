# Pytest
import pytest

# NumPy
import numpy as np

# DR-LQG
from drlqg.distributions import Normal
from drlqg.systems import LinearZeroMeanGaussianSystem
from drlqg.controllers import HistoryAffineController
from drlqg.disturbances import StationaryZeroMeanNormalDisturbancesXVW, \
    StationaryNormalDisturbancesXVW
from drlqg.game import DRLinearStationaryZeroMeanGaussianGame, \
    DRAffineStationaryGaussian1DGame

@pytest.mark.slow
def test_br_equivalent_to_zero_mean_solution(
        n: int = 1, m: int = 1, p: int = 1, T: int = 3,
        grid_params: dict[str, int] = {
            "N_v_cov_eig": 15, "N_v_cov_theta": 1,
            "N_w_cov_eig": 15, "N_w_cov_theta": 1,
        }
    ):
    # Random seed
    np.random.seed(0)

    system = LinearZeroMeanGaussianSystem.random(n, m, p, T)
    x_reference = Normal(np.zeros(n), np.zeros((n, n)))
    v_reference = Normal(np.zeros(n), np.diag(np.random.rand(n) + 3))
    w_reference = Normal(np.zeros(p), 2 * np.diag(np.random.randn(p) + 0.5))
    r_v_bound = np.random.rand() * 0.5 + 1
    r_w_bound = np.random.rand() * 0.5 + 1

    xvw_reference = StationaryZeroMeanNormalDisturbancesXVW(
        x=x_reference,
        v=v_reference,
        w=w_reference,
        T=T
    )

    game = DRLinearStationaryZeroMeanGaussianGame(
        system=system,
        xvw_reference=xvw_reference,
        r_x_bound=0,
        r_v_bound=r_v_bound,
        r_w_bound=r_w_bound,
    )

    policy = HistoryAffineController.random(n, m, p, T, affine_term=False)
    policy = HistoryAffineController(policy.U_t_tau / 10, policy.q_t)

    _, v_1, w_1 = game.best_disturbances_responses_to_policy(policy)[0]

    v_2, w_2 = game.best_disturbances_v_w_responses_to_policy_via_grid_search(
        policy, grid_params=grid_params
    )[0]

    _, P_v, P_w = game.compute_policy_P_stationary_matrices(policy)

    # Assert that neither G_1 nor H_1 are zero matrices, which can only happen
    # if U == 0 and G^T H G == 0.
    # This almost never occurs here, since U is randomly generated.
    # This is important because if they are zero, there might be multliple best
    # responses to the policy, and the obtained solutions might not be equal.
    if np.allclose(P_v, 0) or np.allclose(P_w, 0):
        return

    # Check that the grid search solution is close to the optimal solution
    J_opt = game.expected_cost(
        policy,
        StationaryZeroMeanNormalDisturbancesXVW(
            x=x_reference, v=v_1, w=w_1, T=T
        )
    )
    J_grid = game.expected_cost(
        policy,
        StationaryZeroMeanNormalDisturbancesXVW(
            x=x_reference, v=v_2, w=w_2, T=T
        )
    )
    assert J_grid > J_opt * 0.95

    np.testing.assert_allclose(v_1.cov, v_2.cov, rtol=0.5, atol=0.1)
    np.testing.assert_allclose(w_1.cov, w_2.cov, rtol=0.5, atol=0.1)

    # TODO
    # assert game.check_disturbances_optimality(policy, (v, w))

@pytest.mark.slow
def test_br_equivalent_to_zero_mean_solution_multi_dim():
    n, m, p, T = 2, 9, 1, 8
    grid_params={
            "N_v_cov_eig": 35, "N_v_cov_theta": 41,
            "N_w_cov_eig": 3, "N_w_cov_theta": 13,
    }
    test_br_equivalent_to_zero_mean_solution(n, m, p, T, grid_params)

@pytest.mark.slow
def test_br_satisfy_optimality_conditions_1d_random():

    # Random seed
    np.random.seed(0)

    for _ in range(20):
        T = int(np.random.randint(1, 10))
        test_br_satisfy_optimality_conditions_1d(T)

def test_br_satisfy_optimality_conditions_1d(T: int = 5):
    n, m, p, T = 1, 1, 1, T
    system = LinearZeroMeanGaussianSystem.random(n, m, p, T)
    v_reference = Normal(np.random.rand() * 7, np.random.rand() + 2)
    w_reference = Normal(np.random.rand() + 3, 2 * np.random.rand() + 1.5)
    r_v_bound = np.random.rand() * 0.9 + 0.3
    r_w_bound = np.random.rand() * 0.5 + 0.2

    game = DRAffineStationaryGaussian1DGame(
        system=system,
        x_reference = Normal(np.zeros(n), np.zeros((n, n))),
        v_reference=v_reference,
        w_reference=w_reference,
        r_x_bound=0,
        r_v_bound=r_v_bound,
        r_w_bound=r_w_bound,
    )

    # q = 0 ?
    policy = HistoryAffineController.random(n, m, p, T, affine_term=True)
    policy = HistoryAffineController(policy.U_t_tau / 2, policy.q_t)

    disturbances_xvw = game.best_disturbances_responses_to_policy(policy)[0]
    # TODO. add assert
    game.verify_disturbances_optimality(policy, disturbances_xvw)

    # TODO: random disturbances
    vv = np.random.rand() * r_v_bound
    ww = np.random.rand() * r_w_bound
    vv_alpha = np.random.rand() * np.pi
    ww_alpha = np.random.rand() * np.pi
    disturbances_xvw_random = StationaryNormalDisturbancesXVW(
        x=Normal(0,0),
        v=Normal(v_reference.mean + vv * np.cos(vv_alpha),
                 v_reference.cov + vv**2 * np.sin(vv_alpha)**2),
        w=Normal(w_reference.mean + ww * np.cos(ww_alpha),
                 w_reference.cov + ww**2 * np.sin(ww_alpha)**2),
        T=T
    )
    # TODO add assert not
    game.verify_disturbances_optimality(policy, disturbances_xvw_random)
    # very unlikely to be optimal
