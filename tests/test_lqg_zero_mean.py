# Pytest
import pytest

# NumPy
import numpy as np

# DR-LQG
from drlqg.systems import LinearZeroMeanGaussianSystem, \
    LTIZeroMeanGaussianSystem
from drlqg.controllers import LQGZeroMeanController, HistoryAffineController
from drlqg.simulation import Simulation
from drlqg.distributions import Normal

# Tests
from tests.test_batch_representation import \
    assert_allclose_weigthed_by_A_cumulative_norm

# Random seed
np.random.seed(0)

def test_lqg_batch_representation():

    n, m, p, T = 4, 3, 6, 11

    # Random initial state
    x_0 = np.random.rand(n)

    # Random initial state belief
    x_0_estimate_mean = -3 + np.random.rand(n)
    x_0_estimate_cov = (lambda x: x @ x.T)(np.random.rand(n, n))
    x_0_estimate = Normal(x_0_estimate_mean, x_0_estimate_cov)

    # Random system
    system = LinearZeroMeanGaussianSystem.random(n, m, p, T, stable_A_t=False)

    # Build LQG controller and run simulation
    controller = LQGZeroMeanController(system, x_0_estimate)
    episode = Simulation(system, controller, x_0).run_episode()

    # Extract control inputs and process noise disturbances
    u = episode.control_inputs.flatten()
    y = episode.observations.flatten()

    # Compute matrices U, q such that u = U @ y + q
    U, q = controller.batch_Uq
    # Note: `q` will capture `x_0_estimate_mean`.

    # Check
    u_test = U @ y + q
    assert_allclose_weigthed_by_A_cumulative_norm(
        u.reshape(T, m), u_test.reshape(T, m), system.A_t_array(),
        rtol=1e-5, atol=1e-4
    )

def test_lqg_batch_representation_purified_outputs():

    n, m, p, T = 9, 3, 5, 27

    # Random initial state
    x_0 = np.random.rand(n)

    # Random initial state belief
    x_0_estimate_mean = -3 + np.random.rand(n)
    x_0_estimate_cov = (lambda x: x @ x.T)(np.random.rand(n, n))
    x_0_estimate = Normal(x_0_estimate_mean, x_0_estimate_cov)

    # Random system
    system = LinearZeroMeanGaussianSystem.random(n, m, p, T, stable_A_t=True)

    # Build LQG controller and run simulation
    controller = LQGZeroMeanController(system, x_0_estimate)
    episode = Simulation(system, controller, x_0).run_episode()

    # Batch representation matrices
    L, G, H, B, C, Q, R = system.batch_LGHBCQR
    D = C @ G

    # Extract
    x = episode.states.flatten()
    u = episode.control_inputs.flatten()
    v = episode.disturbances.flatten()
    y = episode.observations.flatten()
    w = y - C @ x

    # Compute purified outputs
    eta = D @ v + w + C @ L @ x_0

    # Compute matrices U_eta, q_eta such that u = U_eta @ eta + q_eta
    U_eta, q_eta = controller.batch_Uq_purified_outputs(system)
    u_test = U_eta @ eta + q_eta
    # Note: `q_eta` will capture `x_0_estimate_mean`.

    # Check
    assert_allclose_weigthed_by_A_cumulative_norm(
        u.reshape(T, m), u_test.reshape(T, m), system.A_t_array(),
        rtol=1e-5, atol=1e-4
    )

    # Verify matrices S, s for the transformation y = S @ eta + s
    U_eta, q_eta, S, s = controller._compute_batch_Uq_purified_outputs(
            np.zeros(system.n), system, return_S_s=True
    )

    y_test = S @ eta + s
    assert_allclose_weigthed_by_A_cumulative_norm(
        y.reshape(T, p), y_test.reshape(T, p), system.A_t_array(),
        rtol=1e-5, atol=1e-4
    )

    # Verify equivalence with the `batch_Uq_purified_outputs` method
    U_eta_2, q_eta_2 = controller.batch_Uq_purified_outputs(system)
    np.testing.assert_equal(U_eta, U_eta_2)
    np.testing.assert_equal(q_eta, q_eta_2)

    # Other approach is equivalent
    _, _, S_2, s_2 = controller._compute_batch_Uq_purified_outputs(
        np.zeros(system.n), system,
        return_S_s=True, approach=1
    )
    np.testing.assert_allclose(S, S_2, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(s, s_2, rtol=1e-5, atol=1e-4)

@pytest.mark.slow
def test_lqg():
    for _ in range(1000):
        test_lqg_batch_representation()
        test_lqg_batch_representation_purified_outputs()

def test_history_affine_controller():
    n, m, p, T = 11, 8, 5, 7
    system = LinearZeroMeanGaussianSystem.random(n, m, p, T, stable_A_t=False)
    lqg = LQGZeroMeanController(system, Normal(np.random.randn(n), 3*np.eye(n)))
    lqg_uq = lqg.to_history_affine_controller()
    U, q = lqg.batch_Uq

    np.testing.assert_equal(U, lqg_uq.U)
    np.testing.assert_equal(q, lqg_uq.q)

def expected_cost(
        n: int, m: int, p: int, T: int,
        SystemType = LinearZeroMeanGaussianSystem,
        N=10000):

    # Random system
    system = SystemType.random(n, m, p, T, stable_A_t=False) # stable_A_t=False

    # Initial state estimate distribution with non-zero covariance
    x_0_estimate_mean = 10 * np.random.randn(n)
    x_0_estimate_cov = (lambda L: L @ L.T)(np.random.randn(n, n))
    x_0_estimate = Normal(x_0_estimate_mean, x_0_estimate_cov)

    # Compute LQG expected cost analytically
    lqg = LQGZeroMeanController(system, x_0_estimate)

    # Analytical expected costs
    J_analytical_dp = lqg.analytical_expected_cost(mode="dp")
    J_analytical_alphas = lqg.analytical_expected_cost(mode="dp_alpha")
    J_analytical_affine = lqg.analytical_expected_cost(mode="batch_via_affine")

    # Analytical cost for (U, q) controller
    lqg_uq = lqg.to_history_affine_controller()
    simulation_uq = Simulation(system, lqg_uq, x_0_estimate)
    J_analytical_uq = simulation_uq.analytical_expected_cost()

    # Analytical cost through Simulation
    simulation = Simulation(system, lqg, x_0_estimate)
    J_analytical_sim = simulation.analytical_expected_cost()

    # Monte Carlo simulation
    episodes = simulation.run_n_episodes(N)
    J_num = episodes.average_total_cost

    # Monte Carlo simulation for (U, q) controller
    simulation_uq = Simulation(system, lqg_uq, x_0_estimate)
    episodes_uq = simulation_uq.run_n_episodes(N)
    J_num_uq = episodes_uq.average_total_cost

    # Verify expected costs
    delta = 2/np.sqrt(N)
    assert J_analytical_dp == pytest.approx(J_analytical_alphas,
                                            rel=1e-5, abs=1e-5)
    assert J_analytical_dp == pytest.approx(J_analytical_affine,
                                            rel=1e-2, abs=1e-2)
    assert J_analytical_dp == pytest.approx(J_analytical_sim,
                                            rel=1e-3, abs=1e-3)
    assert J_analytical_dp == pytest.approx(J_analytical_uq,
                                            rel=1e-3, abs=1e-3)
    assert J_analytical_dp == pytest.approx(J_num, rel=delta, abs=delta)
    assert J_analytical_dp == pytest.approx(J_num_uq, rel=delta, abs=delta)

def test_expected_cost_lti_fast():
    expected_cost(n=1, m=2, p=2, T=3, N=100)
    expected_cost(n=2, m=1, p=2, T=3, N=100,
                  SystemType=LTIZeroMeanGaussianSystem)

@pytest.mark.slow
def test_lqg_expected_cost():
    for _ in range(10):
        expected_cost(n=4, m=3, p=2, T=6)
        expected_cost(n=4, m=2, p=3, T=7, SystemType=LTIZeroMeanGaussianSystem)

def lqg_local_optimality(n, m, p, T):

    # Random system
    system = LinearZeroMeanGaussianSystem.random(n, m, p, T, stable_A_t=False)

    # Initial state estimate distribution with zero covariance
    x_0_estimate_mean = 10 * np.random.randn(n)
    x_0_estimate_cov = (lambda L: L @ L.T)(np.random.randn(n, n))
    x_0_estimate = Normal(x_0_estimate_mean, x_0_estimate_cov)

    # LQG controller
    lqg = LQGZeroMeanController(system, x_0_estimate)
    J = lqg.analytical_expected_cost()

    # History affine controller (U, q)
    lqg_uq = lqg.to_history_affine_controller()
    U, q = lqg_uq.U, lqg_uq.q

    def validate_inferior_controller(U_edit, q_edit):
        lqg_uq_edit = HistoryAffineController.from_batch_representation(
            U_edit, q_edit, T
        )
        simulation = Simulation(system, lqg_uq_edit, x_0_estimate)
        J_edit = simulation.analytical_expected_cost()
        assert J_edit >= J - 1e-7

    # Edit U to check optimality
    # Note: only change the lower "block" triangular part, like "stairs".
    eps = max(1e-5, np.abs(U).mean()/1e3)
    U_edit = U.copy()
    for t in range(T):
        for tau in range(t+1):
            for i in range(m):
                for j in range(p):
                    for sign in [-1, 1]:
                        ii, jj = t * m + i, tau * p + j
                        U_edit[ii, jj] += sign * eps
                        validate_inferior_controller(U_edit, q)
                        U_edit.flags.writeable = True # to avoid copies
                        U_edit[ii, jj] -= sign * eps

    q_edit = q.copy()
    for i in range(len(q)):
        for sign in [-1, 1]:
            q_edit[i] += sign * eps
            validate_inferior_controller(U, q_edit)
            q_edit.flags.writeable = True # to avoid copies
            q_edit[i] = q[i]

def test_lqg_local_optimality_fast():
    lqg_local_optimality(n=2, m=1, p=2, T=3)

@pytest.mark.slow
def test_lqg_local_optimality():
    for _ in range(100):
        lqg_local_optimality(n=5, m=3, p=2, T=5)
