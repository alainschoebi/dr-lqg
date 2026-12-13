# Pytest
import pytest

# NumPy
import numpy as np

# DR-LQG
from drlqg.systems import LinearGaussianSystem, \
    LinearSystemCopyWithDisturbances
from drlqg.disturbances import ZeroMeanNormalDisturbance
from drlqg.controllers import HistoryAffineController
from drlqg.utils import causality_mask, causality_mask_batch

# Logging
from alutils import get_logger
logger = get_logger(__name__)

# Random seed
np.random.seed(0)

def test_history_affine_controller():
    n, m, p, T = 7, 4, 3, 10

    U_t_tau, q_t = np.zeros((T, T, m, p)), np.zeros((T, m))
    for t in range(T):
        q_t[t] = np.random.rand(m)
        for tau in range(T):
            U_t_tau[t, tau] = np.random.rand(m, p)

    with pytest.raises(Exception):
        controller = HistoryAffineController(U_t_tau, q_t)

    with pytest.raises(ValueError): U_t_tau[0, 0, 0, 0] = 3 # read-only
    with pytest.raises(ValueError): q_t[0, 0] = 4 # read-only

    U_t_tau, q_t = np.zeros((T, T, m, p)), np.zeros((T, m))
    for t in range(T):
        q_t[t] = np.random.rand(m)
        for tau in range(0, t+1):
            U_t_tau[t, tau] = np.random.rand(m, p)

    controller = HistoryAffineController(U_t_tau, q_t)

    U_t_tau = U_t_tau.copy()
    U_t_tau[3, 4] = np.random.rand(m, p)
    with pytest.raises(Exception):
        controller = HistoryAffineController(U_t_tau, q_t)

    U_t_tau = U_t_tau.copy()
    U_t_tau[3, 4] = np.zeros((m, p))

    controller = HistoryAffineController(U_t_tau, q_t)
    F, q = controller.U, controller.q

    controller_2 = HistoryAffineController.from_batch_representation(F, q, T)
    U_t_tau_2, q_t_2 = controller_2.U_t_tau, controller_2.q_t

    np.testing.assert_array_equal(U_t_tau, U_t_tau_2)
    np.testing.assert_array_equal(q_t, q_t_2)

    controller = HistoryAffineController.random(n, m, p, T)
    U, q = controller.U, controller.q
    controller2 = HistoryAffineController.from_batch_representation(U, q, T)
    U2, q2 = controller2.U, controller2.q
    np.testing.assert_array_equal(U, U2)
    np.testing.assert_array_equal(q, q2)

    controller = HistoryAffineController.random(n, m, p, T, affine_term=False)
    np.testing.assert_array_equal(controller.q_t, np.zeros((T,m)))
    np.testing.assert_array_equal(controller.q, np.zeros(T*m))

def test_from_batch_Uq_purified(n: int = 7, m: int = 4, p: int = 3, T: int = 5):

    F_t_tau, q_t = np.zeros((T, T, m, p)), np.random.rand(T, m)
    for t in range(T):
        for tau in range(0, t+1):
            F_t_tau[t, tau] = np.random.rand(m, p)

    controller = HistoryAffineController(F_t_tau, q_t)

    system = LinearGaussianSystem.random(n, m, p, T)

    U_eta, q_eta = \
        controller.batch_Uq_purified_outputs(system)

    controller_2 = HistoryAffineController.from_batch_representation(
        controller.U, controller.q, T
    )

    controller_3 = HistoryAffineController.from_batch_Uq_purified_outputs(
        U_eta, q_eta, system
    )

    # If U_eta gets too large, skip the test
    if np.abs(U_eta).max() > 1e8:
        return

    np.testing.assert_allclose(
        controller.U_t_tau, controller_2.U_t_tau, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        controller.q_t, controller_2.q_t, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        controller.U_t_tau, controller_3.U_t_tau, atol=1e-3, rtol=1e-4
    )
    np.testing.assert_allclose(
        controller.q_t, controller_3.q_t, atol=1e-3, rtol=1e-4
    )

def test_causality():
    n, m, p, T = 7, 4, 3, 10

    M = causality_mask(m, p, T)
    M_batch = causality_mask_batch(m, p, T)

    U_t_tau, q_t = np.random.randn(T, T, m, p), np.random.randn(T, m)
    U_t_tau[~M] = 0
    HistoryAffineController(U_t_tau, q_t, make_read_only=False)

    U, q = np.random.randn(m*T, p*T), np.random.randn(m*T)
    U[~M_batch] = 0
    HistoryAffineController.from_batch_representation(
        U, q, T, make_read_only=False
    )

    U_t_tau[2, 3, 0, 0] = 3
    with pytest.raises(Exception):
        HistoryAffineController(U_t_tau, q_t, make_read_only=False)

    U_t_tau[2, 3, 0, 0] = 0
    U_t_tau[4, 9, m-1, p-1] = -7
    with pytest.raises(Exception):
        HistoryAffineController(U_t_tau, q_t, make_read_only=False)

    U[5*m + 2, 7*p + 1] = 3
    with pytest.raises(Exception):
        HistoryAffineController.from_batch_representation(
            U, q, T, make_read_only=False
        )

    U[5*m + 2, 7*p + 1] = 0
    U[8*m + 1, 9*p + 0] = -7
    with pytest.raises(Exception):
        HistoryAffineController.from_batch_representation(
            U, q, T, make_read_only=False
        )

    controller = HistoryAffineController.random(n, m, p, T)
    assert np.all(controller.U[~M_batch] == 0) and \
           np.all(controller.U_t_tau[~M] == 0)

@pytest.mark.slow
def test_from_batch_Uq_purified_random(N: int = 200):
    n_skipped_test = 0
    for _ in range(N):
        n, m, p, T = map(lambda x: int(x), np.random.randint(1, 10, size=4))
        n_skipped_test += test_from_batch_Uq_purified(n, m, p, T) == False

    logger.info(
        f"{n_skipped_test} tests were skipped out of {N} " +
        f"({n_skipped_test/N*100:.2f}%)."
    )


def test_purified_output_approaches(
        n: int = 5, m: int = 2, p: int = 3, T: int = 17
    ):

    system = LinearGaussianSystem.random(n, m, p, T, stable_A_t=True)
    controller = HistoryAffineController.random(n, m, p, T, affine_term=False)
    init_model_state = np.zeros(n)

    # Note: since q = 0 and init_model_state = 0, the resulting q_eta and s will
    # be zero for all approaches.

    U_eta_1, q_eta_1, S_1, s_1 = controller._compute_batch_Uq_purified_outputs(
        init_model_state=init_model_state,
        system=system,
        approach=1,
        return_S_s=True
    )
    U_eta_2, q_eta_2, S_2, s_2 = controller._compute_batch_Uq_purified_outputs(
        init_model_state=init_model_state,
        system=system,
        approach=2,
        return_S_s=True
    )
    U_eta_3, q_eta_3 = controller._compute_batch_Uq_purified_outputs(
        init_model_state=init_model_state,
        system=system,
        approach=3,
        )
    U_eta_4, q_eta_4, S_4, s_4 = controller._compute_batch_Uq_purified_outputs(
        init_model_state=init_model_state,
        system=system,
        approach=4,
        return_S_s=True
    )
    U_eta_5, q_eta_5, S_5, s_5 = controller._compute_batch_Uq_purified_outputs(
        init_model_state=init_model_state,
        system=system,
        approach=5,
        return_S_s=True
    )
    U_eta_6, q_eta_6, S_6, s_6 = controller._compute_batch_Uq_purified_outputs(
        init_model_state=init_model_state,
        system=system,
        approach=6,
        return_S_s=True
    )
    U_eta_7, q_eta_7, S_7, s_7 = controller._compute_batch_Uq_purified_outputs(
        init_model_state=init_model_state,
        system=system,
        approach=7,
        return_S_s=True
    )

    # Check that all approaches yield the same results
    np.testing.assert_allclose(
        U_eta_1, U_eta_2, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        q_eta_1, q_eta_2, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        S_1, S_2, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        s_1, s_2, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        U_eta_1, U_eta_3, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        q_eta_1, q_eta_3, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        U_eta_1, U_eta_4, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        q_eta_1, q_eta_4, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        S_1, S_4, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        s_1, s_4, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        U_eta_1, U_eta_5, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        q_eta_1, q_eta_5, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        S_1, S_5, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        s_1, s_5, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        U_eta_1, U_eta_6, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        q_eta_1, q_eta_6, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        S_1, S_6, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        s_1, s_6, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        U_eta_1, U_eta_7, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        q_eta_1, q_eta_7, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        S_1, S_7, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        s_1, s_7, atol=1e-5, rtol=1e-5
    )

def test_purified_output_indirect(
        n: int = 5, m: int = 2, p: int = 3, T: int = 10
    ):
    system = LinearGaussianSystem.random(n, m, p, T, stable_A_t=True)
    controller = HistoryAffineController.random(n, m, p, T, affine_term=True)
    U_eta, q_eta = controller.batch_Uq_purified_outputs(system)

    (UCL, UCG, U_eta_2), (HUC_I_L, HUC_I_G, HU) = \
        controller.analytical_expected_cost_useful_matrices(system)

    np.testing.assert_allclose(U_eta, U_eta_2, atol=1e-5, rtol=1e-5)

def test_analytical_expected_cost_matrices(
        n: int = 5, m: int = 2, p: int = 3, T: int = 10
    ):
    system = LinearGaussianSystem.random(n, m, p, T, stable_A_t=True)
    controller = HistoryAffineController.random(n, m, p, T, affine_term=True)

    (N_xx, N_vv, N_ww), (N_xv, N_xw, N_vw), (n_x, n_v, n_w), c = \
        controller._analytical_expected_cost_N_n_matrices_non_robust(system)

    (N_xx_2, N_vv_2, N_ww_2), (N_xv_2, N_xw_2, N_vw_2), \
    (n_x_2, n_v_2, n_w_2), c_2 = \
        controller._analytical_expected_cost_N_n_matrices(system)

    # Verify that the results match
    np.testing.assert_allclose(N_xx, N_xx_2, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_vv, N_vv_2, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_ww, N_ww_2, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_xv, N_xv_2, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_xw, N_xw_2, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_vw, N_vw_2, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(n_x, n_x_2, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(n_v, n_v_2, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(n_w, n_w_2, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(c, c_2, atol=1e-5, rtol=1e-5)

    # Change distrubances, shouldn't change the matrices
    v_covs = [(lambda x: x @ x.T)(np.random.randn(n, n)) for _ in range(T)]
    v_covs_lambda = lambda t: v_covs[t]
    w_covs = [(lambda x: x @ x.T)(np.random.randn(p, p)) for _ in range(T)]
    w_covs_lambda = lambda t: w_covs[t]
    system = LinearSystemCopyWithDisturbances(
        system,
        ZeroMeanNormalDisturbance(v_covs_lambda, T),
        ZeroMeanNormalDisturbance(w_covs_lambda, T),
    )
    # Note: the disturbances themselves don't have any effect on the matrices...

    (N_xx_3, N_vv_3, N_ww_3), (N_xv_3, N_xw_3, N_vw_3), \
    (n_x_3, n_v_3, n_w_3), c_3 = \
        controller._analytical_expected_cost_N_n_matrices_non_robust(system)

    (N_xx_4, N_vv_4, N_ww_4), (N_xv_4, N_xw_4, N_vw_4), \
    (n_x_4, n_v_4, n_w_4), c_4 = \
        controller._analytical_expected_cost_N_n_matrices(system)

    (N_xx_5, N_vv_5, N_ww_5) = controller.expected_cost_P_matrices(system)

    # Verify that the results match
    np.testing.assert_allclose(N_xx, N_xx_3, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_vv, N_vv_3, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_ww, N_ww_3, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_xv, N_xv_3, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_xw, N_xw_3, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_vw, N_vw_3, atol=1e-5, rtol=1e-5)

    np.testing.assert_allclose(n_x, n_x_3, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(n_v, n_v_3, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(n_w, n_w_3, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(c, c_3, atol=1e-5, rtol=1e-5)

    np.testing.assert_allclose(N_xx, N_xx_4, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_vv, N_vv_4, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_ww, N_ww_4, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_xv, N_xv_4, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_xw, N_xw_4, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_vw, N_vw_4, atol=1e-5, rtol=1e-5)

    np.testing.assert_allclose(n_x, n_x_4, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(n_v, n_v_4, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(n_w, n_w_4, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(c, c_4, atol=1e-5, rtol=1e-5)

    np.testing.assert_allclose(N_xx, N_xx_5, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_vv, N_vv_5, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_ww, N_ww_5, atol=1e-5, rtol=1e-5)

    # Stationary disturbances case
    # Note: the actual disturbances affecting the system don't matter here.
    (P_x_6, P_v_6, P_w_6), (N_xx_6, N_vv_6, N_ww_6), (N_xv_6, N_xw_6, N_vw_6), \
    (n_x_6, n_v_6, n_w_6), c_6 = \
        controller._analytical_expected_cost_P_N_n_stationary_matrices(system)

    P_x_7, P_v_7, P_w_7 = controller.expected_cost_P_stationary_matrices(system)

    # The matrices for the initial state are the same as for the non-stationary
    np.testing.assert_allclose(N_xx, N_xx_6, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_xx, P_x_6, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_xx, P_x_7, atol=1e-5, rtol=1e-5)

    np.testing.assert_allclose(P_v_6, P_v_7, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(P_w_6, P_w_7, atol=1e-5, rtol=1e-5)

    # Zero offset case, i.e., q == 0
    controller = HistoryAffineController.random(n, m, p, T, affine_term=False)
    (N_xx_8, N_vv_8, N_ww_8), (N_xv_8, N_xw_8, N_vw_8), \
    (n_x_8, n_v_8, n_w_8), c_8 = \
        controller._analytical_expected_cost_N_n_matrices_non_robust(system)

    (N_xx_9, N_vv_9, N_ww_9), (N_xv_9, N_xw_9, N_vw_9), \
    (n_x_9, n_v_9, n_w_9), c_9 = \
        controller._analytical_expected_cost_N_n_matrices(system)

    # Verify that the results match
    np.testing.assert_allclose(N_xx_8, N_xx_9, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_vv_8, N_vv_9, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_ww_8, N_ww_9, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_xv_8, N_xv_9, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_xw_8, N_xw_9, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(N_vw_8, N_vw_9, atol=1e-5, rtol=1e-5)

    # Assert that n_x, n_v, n_w and c are zero
    np.testing.assert_array_equal(n_x_8, np.zeros(n))
    np.testing.assert_array_equal(n_v_8, np.zeros(n*T))
    np.testing.assert_array_equal(n_w_8, np.zeros(p*T))
    np.testing.assert_array_equal(c_8, 0.0)

    np.testing.assert_array_equal(n_x_9, np.zeros(n))
    np.testing.assert_array_equal(n_v_9, np.zeros(n*T))
    np.testing.assert_array_equal(n_w_9, np.zeros(p*T))
    np.testing.assert_array_equal(c_9, 0.0)
