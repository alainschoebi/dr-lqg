# Pytest
import pytest

# NumPy
import numpy as np

# SciPy
import scipy as sp

# DR-LQG
from drlqg.distributions import Normal
from drlqg.systems import LTIZeroMeanGaussianSystem, LTIGaussianSystem, \
    LinearZeroMeanGaussianSystem, LinearGaussianSystem
from drlqg.controllers import HistoryAffineController, LQGController, \
    LQGZeroMeanController
from drlqg.utils import causality_mask_batch

# Logging
from alutils import get_logger
logger = get_logger(__name__)

# Random seed
np.random.seed(0)

def test_expected_cost_equivalence():
    n, m, p, T = 7, 4, 3, 8

    system = LTIZeroMeanGaussianSystem.random(n, m, p, T)
    controller = HistoryAffineController.random(n, m, p, T)
    init_state_distribution = Normal.random(n)

    cost_1 = controller._analytical_expected_cost_for_lti_zero_mean_system(
        system, init_state_distribution
    )

    cost_2 = controller._analytical_expected_cost_for_lti_system(
        system, init_state_distribution
    )

    cost_3 = controller._analytical_expected_cost_for_linear_zero_mean_system(
        system, init_state_distribution
    )

    cost_4 = controller._analytical_expected_cost_for_linear_system(
        system, init_state_distribution
    )

    assert cost_1 == pytest.approx(cost_2, rel=1e-5, abs=1e-5)
    assert cost_1 == pytest.approx(cost_3, rel=1e-5, abs=1e-5)
    assert cost_1 == pytest.approx(cost_4, rel=1e-5, abs=1e-5)

    system = LTIGaussianSystem.random(n, m, p, T)

    cost_1 = controller._analytical_expected_cost_for_lti_system(
        system, init_state_distribution
    )

    cost_2 = controller._analytical_expected_cost_for_linear_system(
        system, init_state_distribution
    )

    assert cost_1 == pytest.approx(cost_2, rel=1e-5, abs=1e-5)

    system = LinearZeroMeanGaussianSystem.random(n, m, p, T)

    cost_1 = controller._analytical_expected_cost_for_linear_zero_mean_system(
        system, init_state_distribution
    )

    cost_2 = controller._analytical_expected_cost_for_linear_system(
        system, init_state_distribution
    )

    assert cost_1 == pytest.approx(cost_2, rel=1e-5, abs=1e-5)

def build_system_and_controller():

    system = LinearGaussianSystem.from_lists(
        A_t=[
            np.array([[0.2, 0.8], [0.3, 0.7]]),
            np.array([[0.1, 0.9], [0.4, 0.6]]),
            np.array([[0.5, 0.5], [0.6, 0.4]]),
        ],
        B_t=[
            np.array([[2.1], [1.5]]),
            np.array([[-1.2], [1.8]]),
            np.array([[1.0], [-2.0]]),
        ],
        C_t=[
            np.array([[0.0, 1.0], [1.0, 0.0]]),
            np.array([[1.0, 0.0], [0.0, 3.0]]),
            np.array([[0.5, 0.5], [0.5, -0.5]]),
        ],
        Q_t=[
            np.eye(2),
            np.full((2, 2), 0.4),
            np.array([[2.2, 3.1], [3.1, 7.3]]),
        ],
        R_t=[
            np.array([[0.5]]),
            np.array([[1.0]]),
            np.array([[0.2]]),
        ],
        P=np.array([[3.0, -1], [-1.0, 2.0]]),
        v_t=[
            Normal(np.array([0.1, -0.2]), np.array([[0.01, 0], [0, 0.02]])),
            Normal(np.array([-0.3, 0.4]), np.array([[0.3, 0.1], [0.1, 0.4]])),
            Normal(np.array([-1.3, 2.4]), np.array([[0.4, -0.1], [-0.1, 0.4]])),
        ],
        w_t=[
            Normal(np.zeros(2), np.eye(2)),
            Normal(np.array([0.2, -0.1]), np.array([[0.05, 0], [0, 0.05]])),
            Normal(np.array([-0.5, 0.3]), np.array([[1.4, -0.7], [-0.7, 0.4]])),
        ],
    )

    controller = HistoryAffineController(
        U_t_tau = np.array([
            [ # t = 0
                [ # tau = 0
                    [0.1, 0.8]
                ],
                [ # tau = 1
                    [0, 0]
                ],
                [ # tau = 2
                    [0, 0]
                ]
            ],
            [ # t= 1
                [ # tau = 0
                    [0.2, 0.7]
                ],
                [ # tau = 1
                    [-1.2, 0.7]
                ],
                [ # tau = 2
                    [0, 0]
                ]
            ],
            [ # t = 2
                [ # tau = 0
                    [0.3, 0.6]
                ],
                [ # tau = 1
                    [0.3, 0.9]
                ],
                [ # tau = 2
                    [-1.2, 3.1]
                ]
            ]
        ]),
        q_t = np.array([
            [0.8], [-0.9], [2.1]
        ])
    )

    return system, controller

def test_expected_cost_values():

    system, controller = build_system_and_controller()

    init_state_distribution = Normal(
        np.array([0.5, -0.3]), np.array([[0.6, 0.1], [0.1, 0.3]])
    )

    cost = controller.analytical_expected_cost(
        system, init_state_distribution
    )

    assert cost == pytest.approx(1731.1332268, rel=1e-5, abs=1e-5)

    U_eta_1, q_eta_1 = controller.batch_Uq_purified_outputs(system)

    U_eta_2, q_eta_2, S_2, s_2 = controller._compute_batch_Uq_purified_outputs(
        init_model_state=np.zeros(2),
        system=system,
        return_S_s=True
    )

    U_eta_3 = np.array(
        [[ 0.1    ,  0.8    ,  0.     ,  0.     ,  0.     ,  0.     ],
         [ 0.263  ,  1.204  , -1.2    ,  0.7    ,  0.     ,  0.     ],
         [-0.77553, -3.49524,  6.312  , -2.607  , -1.2    ,  3.1    ]]
    )
    q_eta_3 = np.array([ 0.8    , -0.396  ,  6.02076])

    S_3 = np.array(
        [[ 1.    ,  0.    ,  0.    ,  0.    ,  0.    ,  0.    ],
         [ 0.    ,  1.    ,  0.    ,  0.    ,  0.    ,  0.    ],
         [ 0.21  ,  1.68  ,  1.    ,  0.    ,  0.    ,  0.    ],
         [ 0.45  ,  3.6   ,  0.    ,  1.    ,  0.    ,  0.    ],
         [ 0.2439,  1.6812, -0.36  ,  0.21  ,  1.    ,  0.    ],
         [-0.4035, -1.878 ,  1.8   , -1.05  ,  0.    ,  1.    ]]
    )
    s_3 = np.array([0.    , 0.    , 1.68  , 3.6   , 1.2012, 0.522 ])

    np.testing.assert_allclose(U_eta_1, U_eta_2, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(U_eta_1, U_eta_3, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(q_eta_1, q_eta_2, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(q_eta_1, q_eta_3, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(S_2, S_3, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(s_2, s_3, rtol=1e-5, atol=1e-5)

    # LQG controller
    lqg = LQGController(system, init_state_distribution)
    J_dp = lqg.analytical_expected_cost(
        system, init_state_distribution, mode="dp"
    )
    J_an = lqg.analytical_expected_cost(
        system, init_state_distribution, mode="batch_via_affine"
    )

    assert J_dp == pytest.approx(J_an, rel=1e-5, abs=1e-5)
    assert J_dp == pytest.approx(10.34795129, rel=1e-5, abs=1e-5)
    assert J_an == pytest.approx(10.34795129, rel=1e-5, abs=1e-5)

def test_expected_cost_matrices():

    system, controller = build_system_and_controller()

    # Test batch matrices
    L, G, H, B, C, Q, R = system.batch_LGHBCQR
    np.testing.assert_allclose(L[:2, :], np.eye(2))
    np.testing.assert_allclose(L[2:4, :], system.A_t(0))
    np.testing.assert_allclose(L[4:6, :], system.A_t(1) @ system.A_t(0))
    np.testing.assert_allclose(
        L[6:, :], system.A_t(2) @ system.A_t(1) @ system.A_t(0)
    )

    np.testing.assert_allclose(G[2:4, 0:2], np.eye(2))
    np.testing.assert_allclose(G[4:6, 2:4], np.eye(2))
    np.testing.assert_allclose(G[6:8, 4:6], np.eye(2))
    np.testing.assert_allclose(G[4:6, 0:2], system.A_t(1))
    np.testing.assert_allclose(G[6:8, 0:2], system.A_t(2) @ system.A_t(1))
    np.testing.assert_allclose(G[6:8, 2:4], system.A_t(2))
    assert np.all(G[:2] == 0)
    M = causality_mask_batch(2, 2, 3)
    assert np.all(G[2:][~M] == 0)

    np.testing.assert_allclose(H, G @ B, rtol=1e-5, atol=1e-5)

    np.testing.assert_allclose(B[:2, :1], system.B_t(0))
    np.testing.assert_allclose(B[2:4, 1:2], system.B_t(1))
    np.testing.assert_allclose(B[4:, 2:], system.B_t(2))
    assert B.shape == (6, 3)

    np.testing.assert_allclose(C[0:2, 0:2], system.C_t(0))
    np.testing.assert_allclose(C[2:4, 2:4], system.C_t(1))
    np.testing.assert_allclose(C[4:6, 4:6], system.C_t(2))
    assert np.all(C[:, 6:] == 0)
    assert C.shape == (6, 8)

    np.testing.assert_allclose(Q[:2, :2], system.Q_t(0))
    np.testing.assert_allclose(Q[2:4, 2:4], system.Q_t(1))
    np.testing.assert_allclose(Q[4:6, 4:6], system.Q_t(2))
    np.testing.assert_allclose(Q[6:, 6:], system.P)
    assert Q.shape == (8, 8)

    np.testing.assert_allclose(R[:1, :1], system.R_t(0))
    np.testing.assert_allclose(R[1:2, 1:2], system.R_t(1))
    np.testing.assert_allclose(R[2:, 2:], system.R_t(2))
    assert R.shape == (3, 3)

    U_y = controller.U

    # Test analytical expected cost matrices
    U_y, q_y = controller.U, controller.q
    U_eta, q_eta = controller.batch_Uq_purified_outputs(system)

    L, G, H, B, C, Q, R = system.batch_LGHBCQR

    (UCL, UCG, U_eta), (HUC_I_L, HUC_I_G, HU) = \
        controller.analytical_expected_cost_useful_matrices(system)

    I_HUyC = np.eye(len(H)) - H @ U_y @ C
    I_HUyC_inv = sp.linalg.solve_triangular(I_HUyC, np.eye(len(H)), lower=True)
    np.testing.assert_allclose(UCL, U_eta @ C @ L, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(UCG, U_eta @ C @ G, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        U_eta, controller.batch_Uq_purified_outputs(system)[0],
        rtol=1e-5, atol=1e-5
    )

    np.testing.assert_allclose(
        HUC_I_L, (H @ U_eta @ C + np.eye(len(H))) @ L, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        HUC_I_G, (H @ U_eta @ C + np.eye(len(H))) @ G, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        HU, H @ U_eta, rtol=1e-5, atol=1e-5
    )

    # Check with formulas using U^(y)
    I_HUyC_inv = np.linalg.inv(np.eye(len(H)) - H @ U_y @ C)

    np.testing.assert_allclose(
       UCL, U_y @ C @ I_HUyC_inv @ L,
       rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
       UCG, U_y @ C @ I_HUyC_inv @ G,
       rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        U_eta, U_y @ (np.eye(len(C)) + C @ I_HUyC_inv @ H @ U_y),
        rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        U_eta, U_y @ np.linalg.inv(np.eye(len(C)) - C @ H @ U_y),
        rtol=1e-5, atol=1e-5
    )

    np.testing.assert_allclose(
        HUC_I_L, I_HUyC_inv @ L,
        rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        HUC_I_G, I_HUyC_inv @ G,
        rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        HU, I_HUyC_inv @ H @ U_y,
        rtol=1e-5, atol=1e-5
    )

    # Test against expected values
    np.testing.assert_allclose(
        HUC_I_G, np.array(
            [[  0.   ,   0.   ,   0.   ,   0.   ,   0.   ,   0.   ],
             [  0.   ,   0.   ,   0.   ,   0.   ,   0.   ,   0.   ],
             [  1.   ,   0.   ,   0.   ,   0.   ,   0.   ,   0.   ],
             [  0.   ,   1.   ,   0.   ,   0.   ,   0.   ,   0.   ],
             [  1.54 ,  -1.62 ,   1.   ,   0.   ,   0.   ,   0.   ],
             [ -1.76 ,   4.38 ,   0.   ,   1.   ,   0.   ,   0.   ],
             [  5.437,  -6.876,   1.45 ,  -1.65 ,   1.   ,   0.   ],
             [-10.874,  17.292,  -1.3  ,   4.7  ,   0.   ,   1.   ]]
        ),
        rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        HUC_I_L, np.array(
            [[ 1.     ,  0.     ],
             [ 0.     ,  1.     ],
             [ 1.88   ,  1.01   ],
             [ 1.5    ,  0.85   ],
             [-0.3748 , -0.0616 ],
             [ 4.5212 ,  2.3054 ],
             [-2.78944, -0.99523],
             [11.30888,  5.11946]]
        ),
        rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        HU, np.array(
            [[  0.     ,   0.     ,   0.     ,   0.     ,   0.     ,   0.     ],
             [  0.     ,   0.     ,   0.     ,   0.     ,   0.     ,   0.     ],
             [  0.21   ,   1.68   ,   0.     ,   0.     ,   0.     ,   0.     ],
             [  0.15   ,   1.2    ,   0.     ,   0.     ,   0.     ,   0.     ],
             [ -0.1596 ,  -0.1968 ,   1.44   ,  -0.84   ,   0.     ,   0.     ],
             [  0.6474 ,   3.5592 ,  -2.16   ,   1.26   ,   0.     ,   0.     ],
             [ -0.53163,  -1.81404,   5.952  ,  -2.397  ,  -1.2    ,   3.1    ],
             [  1.71426,   8.29608, -12.624  ,   5.214  ,   2.4    ,  -6.2    ]]
        ),
        rtol=1e-5, atol=1e-5
    )

def test_expected_cost_lqg_matrices(
        n: int = 4, m: int = 2, p: int = 3, T: int = 7,
    ):
    system = LinearZeroMeanGaussianSystem.random(n, m, p, T, stable_A_t=False)
    init_state = Normal.random(system.n, zero_mean=True)
    lqg = LQGZeroMeanController(system, init_state)

    (UCL, UCG, U_eta), (HUC_I_L, HUC_I_G, HU) = \
        HistoryAffineController.analytical_expected_cost_useful_matrices(
            lqg, system
        )

    (UCL_2, UCG_2, U_eta_2), (HUC_I_L_2, HUC_I_G_2, HU_2) = \
        LQGZeroMeanController.analytical_expected_cost_useful_matrices(
            lqg, system
        )

    cost = HistoryAffineController.analytical_expected_cost(
        lqg, system, init_state
    )
    cost_2 = lqg.analytical_expected_cost(system, init_state)

    np.testing.assert_allclose(UCL, UCL_2, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(UCG, UCG_2, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(U_eta, U_eta_2, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(HUC_I_L, HUC_I_L_2, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(HUC_I_G, HUC_I_G_2, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(HU, HU_2, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(cost, cost_2, rtol=1e-5, atol=1e-5)

def test_expected_cost_lqg_with_different_systems(
        n: int = 4, m: int = 2, p: int = 3, T: int = 7,
    ):
    system = LinearZeroMeanGaussianSystem.random(n, m, p, T, stable_A_t=False)
    system_lqg = LinearZeroMeanGaussianSystem.random(
        n, m, p, T, stable_A_t=False
    )

    init_state_lqg = Normal.random(system_lqg.n, zero_mean=True)
    init_state = Normal.random(system.n, zero_mean=True)

    lqg = LQGZeroMeanController(system_lqg, init_state_lqg)

    with pytest.raises(ValueError):
        lqg.analytical_expected_cost(system, init_state, mode="dp")

    cost = HistoryAffineController.analytical_expected_cost(
        lqg, system, init_state
    )

    affine_lqg = lqg.to_history_affine_controller()
    cost_2 = HistoryAffineController.analytical_expected_cost(
        affine_lqg, system, init_state
    )

    assert cost == pytest.approx(cost_2, rel=1e-5, abs=1e-5)
