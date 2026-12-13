# Pytest
import pytest

# NumPy
import numpy as np

# DR-LQG
from drlqg.distributions import Normal
from drlqg.systems import LinearZeroMeanGaussianSystem, LinearGaussianSystem
from drlqg.controllers import LQGZeroMeanController, LQGController, \
    HistoryAffineController
from drlqg.simulation import Simulation

# Random seed
np.random.seed(0)

def test_lqg_batch_Uq_purified_outputs(
        n: int = 7, m: int = 5, p:int = 4, T:int = 3
    ):
    system = LinearGaussianSystem.random(n, m, p, T)
    init_state_distribution = Normal(
        np.random.randn(n), (lambda x: x @ x.T)(np.random.rand(n, n))
    )
    lqg = LQGController(system, init_state_distribution)

    # First approach
    U_eta, q_eta = lqg.batch_Uq_purified_outputs(system)

    # Second approach to compute U_eta and q_eta (with init model state)
    D = system.batch_C @ system.batch_G
    U_eta_augmented, q_eta_augmented = \
        lqg.augmented_lqg_controller.batch_Uq_purified_outputs_with_init_model_state(
            lqg.augmented_system, np.append(np.zeros(system.n), 1)
        )
    U_eta_2 = U_eta_augmented
    q_eta_2 = q_eta_augmented - U_eta_augmented @ (
        system.w_t_mean_array().flatten() + \
        D @ system.v_t_mean_array().flatten()
    )

    # Third approach to compute U_eta and q_eta (without init model state)
    D = system.batch_C @ system.batch_G
    U_eta_augmented_3, q_eta_augmented_3 = \
        lqg.augmented_lqg_controller.batch_Uq_purified_outputs(
            lqg.augmented_system,
        )
    U_eta_3 = U_eta_augmented_3
    q_eta_3 = q_eta_augmented_3 - U_eta_augmented_3 @ (
        system.w_t_mean_array().flatten() + \
        D @ system.v_t_mean_array().flatten()
    )
    # => is not equal!

    np.testing.assert_allclose(U_eta, U_eta_2, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(q_eta, q_eta_2, rtol=1e-7, atol=1e-7)

@pytest.mark.slow
def test_lqg_batch_Uq_purified_outputs_random():
    for _ in range(20):
        n, m, p, T = map(lambda x: int(x), np.random.randint(1, 10, size=4))
        test_lqg_batch_Uq_purified_outputs(n, m, p, T)

def test_lqg_system_augmentation(
        n: int = 7, m: int = 5, p: int = 4, T: int = 3
    ):
    system = LinearZeroMeanGaussianSystem.random(n, m, p, T)
    init_model_state = np.random.rand(system.n)
    init_state_distribution = Normal(
        np.random.randn(n), (lambda x: x @ x.T)(np.random.rand(n, n))
    )

    lqg1 = LQGController(system, init_state_distribution,
                         force_augmentation=True)
    lqg2 = LQGZeroMeanController(system, init_state_distribution)
    lqg3 = LQGZeroMeanController(lqg1.augmented_system,
                                 lqg1.augmented_init_state_distribution)

    U1, q1 = lqg1.batch_Uq
    U2, q2 = lqg2.batch_Uq
    U3, q3 = lqg3.batch_Uq
    np.testing.assert_allclose(U1, U2, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(q1, q2, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(U1, U3, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(q1, q3, rtol=1e-7, atol=1e-7)

    U1, q1 = lqg1.batch_Uq_purified_outputs(system)
    U2, q2 = lqg2.batch_Uq_purified_outputs(system)
    U3, q3 = lqg3.batch_Uq_purified_outputs(lqg1.augmented_system)
    np.testing.assert_allclose(U1, U2, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(q1, q2, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(U1, U3, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(q1, q3)

def test_lqg_system_augmentation_random():
    for _ in range(20):
        n, m, p, T = map(lambda x: int(x), np.random.randint(1, 10, size=4))
        test_lqg_system_augmentation(n, m, p, T)

@pytest.mark.slow
def test_lqg_system_augmentation_simulation():
    system = LinearZeroMeanGaussianSystem.random(1, 1, 1, 2)
    x_0_distribution = Normal(2, 1)

    lqg = LQGController(system, x_0_distribution, force_augmentation=True)
    augmented_system = lqg.augmented_system
    x_0_distribution = lqg.init_state_distribution # to match the controller
    augmented_x_0_distribution = lqg.augmented_init_state_distribution

    lqg3 = LQGZeroMeanController(system, x_0_distribution)
    lqg4 = LQGZeroMeanController(augmented_system,
                                 lqg.augmented_init_state_distribution)

    sim_1 = Simulation(system, lqg, x_0_distribution)
    sim_2 = Simulation(augmented_system, lqg.augmented_lqg_controller,
                       augmented_x_0_distribution)
    sim_3 = Simulation(system, lqg3, x_0_distribution)
    sim_4 = Simulation(augmented_system, lqg4, augmented_x_0_distribution)

    J_analytical_1 = sim_1.analytical_expected_cost()
    J_analytical_2 = sim_2.analytical_expected_cost()
    J_analytical_3 = sim_3.analytical_expected_cost()
    J_analytical_4 = sim_4.analytical_expected_cost()

    J_1 = sim_1.run_n_episodes(1000).average_total_cost
    J_2 = sim_2.run_n_episodes(1000).average_total_cost
    J_3 = sim_3.run_n_episodes(1000).average_total_cost
    J_4 = sim_4.run_n_episodes(1000).average_total_cost

    assert J_1 == pytest.approx(J_2, rel=2e-1, abs=1e-5)
    assert J_1 == pytest.approx(J_3, rel=2e-1, abs=1e-5)
    assert J_1 == pytest.approx(J_4, rel=2e-1, abs=1e-5)
    assert J_1 == pytest.approx(J_analytical_1, rel=2e-1, abs=1e-5)

    assert J_analytical_1 == pytest.approx(J_analytical_2, rel=1e-1, abs=1e-1)
    assert J_analytical_1 == pytest.approx(J_analytical_3, rel=1e-1, abs=1e-1)
    assert J_analytical_1 == pytest.approx(J_analytical_4, rel=1e-1, abs=1e-1)

def lqg_local_optimality(n: int, m: int, p: int, T: int):

    # Random system
    system = LinearGaussianSystem.random(n, m, p, T, stable_A_t=False)

    # Initial state estimate distribution with zero covariance
    x_0_estimate_mean = 10 * np.random.randn(n)
    x_0_estimate_cov = (lambda L: L @ L.T)(np.random.randn(n, n))
    x_0_estimate = Normal(x_0_estimate_mean, x_0_estimate_cov)

    # LQG controller
    lqg = LQGController(system, x_0_estimate)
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
        if not J_edit >= J * (1 - 1e-8):
            raise ValueError(
                "The controller is not locally optimal."
            )

    # Edit U to check optimality
    # Note: only change the lower "block" triangular part, like "stairs".
    eps = max(1e-5, np.abs(U).max()/1e3)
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
