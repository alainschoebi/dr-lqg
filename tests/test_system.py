# Pytest
import pytest

# NumPy
import numpy as np

# DR-LQG
from drlqg.systems import (
    LinearSystem, LTISystem, LinearZeroMeanGaussianSystem,
    LTIZeroMeanGaussianSystem
)
from drlqg.controllers import ConstantController, AffineController
from drlqg.simulation import Simulation
from drlqg.distributions import Dirac, Normal

def test_system():

    # Constructors
    LTISystem(1, 0)
    LTISystem(1, 0, 3)
    LTISystem(1, 0, 3, 5, v=Dirac(4), w=Dirac(6))
    LTISystem(1, 0, 3, 5, time_horizon=29, P=3)

    with pytest.raises(Exception):
        LTISystem(1, np.array([5]), 3, 5, v=Dirac(4), w=Dirac(6))
    with pytest.raises(Exception):
        LTISystem(np.array([4]), 0, 3, 5, v=Dirac(4), w=Dirac(6))
    with pytest.raises(Exception): # P must be provided when T < +inf
        LTISystem(1, 1, time_horizon=3)
    with pytest.raises(Exception): # P must be `None` when T = +inf
        LTISystem(1, 0, 3, 5, v=Dirac(4), w=Dirac(6), P=3)
    with pytest.raises(Exception): # P must be `None` when T = +inf
        LTISystem(1, 0, 3, 5, v=Dirac(4), w=Dirac(6), P=0)
    with pytest.raises(Exception): # P must be `None` when T = +inf
        LTISystem(1, 0, 3, 5, v=Dirac(4), w=Dirac(6), P=0, time_horizon=np.inf)

    LTIZeroMeanGaussianSystem(3, 5, v_cov=0, P=2, time_horizon=3)
    LTIZeroMeanGaussianSystem(3, 5, v_cov=9, P=2, time_horizon=9)
    LTIZeroMeanGaussianSystem(-1, 8, w_cov=3, time_horizon=29, P=0)
    LTIZeroMeanGaussianSystem(np.array([[1, 3], [3, 8]]), np.array([[3], [1]]))
    LTIZeroMeanGaussianSystem(np.array([[3]]), np.array([[5, 1]]))
    LTIZeroMeanGaussianSystem(np.eye(5), np.zeros((5, 3)))
    LTIZeroMeanGaussianSystem(np.array([[1]]), np.array([[5]]),
                              C=np.array([[3], [1]]), w_cov=np.eye(2))

    with pytest.raises(Exception):
        LTIZeroMeanGaussianSystem(3, 5, P=2)
    with pytest.raises(Exception):
        LTIZeroMeanGaussianSystem(3, 5, v_cov=8, P=np.array([2]))
    with pytest.raises(Exception):
        LTIZeroMeanGaussianSystem(3, 5, v_cov=-3)
    with pytest.raises(Exception):
        LTIZeroMeanGaussianSystem(3, 5, w_cov=-1)
    with pytest.raises(Exception):
        LTIZeroMeanGaussianSystem(np.array([[1]]), np.array([[3], [1]]),
                          w_cov=-np.eye(2))

    # Random systems
    sys = LTIZeroMeanGaussianSystem.random(3, 5, 2, 3)
    assert sys.dim == (3, 5, 2, 3)
    assert np.all(sys.v.mean == 0)
    assert np.all(sys.w.mean == 0)
    assert np.all(sys.A_t(0) == sys.A_t(1))
    assert np.all(sys.A_t(1) == sys.A_t(2))

    # Time bounded properties access
    with pytest.raises(Exception): sys.A_t(3)
    with pytest.raises(Exception): sys.A_t(-1)
    with pytest.raises(Exception): sys.A_t(1.5)
    with pytest.raises(Exception): sys.A_t("cat")
    with pytest.raises(Exception): sys.B_t(3)
    with pytest.raises(Exception): sys.C_t(3)
    with pytest.raises(Exception): sys.Q_t(3)
    with pytest.raises(Exception): sys.R_t(3)
    with pytest.raises(Exception): sys.v_t(3)
    with pytest.raises(Exception): sys.v_t_mean(3)
    with pytest.raises(Exception): sys.v_t_cov(3)
    with pytest.raises(Exception): sys.w_t(3)
    with pytest.raises(Exception): sys.w_t_mean(3)
    with pytest.raises(Exception): sys.w_t_cov(3)
    sys.A_t(2), sys.B_t(2), sys.C_t(2), sys.Q_t(2), sys.P, sys.R_t(2)
    sys.v_t(2), sys.v_t_mean(2), sys.v_t_cov(2)
    sys.w_t(2), sys.w_t_mean(2), sys.w_t_cov(2)

    # Noise-free dynamics
    A_t = lambda t: np.array([[1, 0], [0, 1]])
    B_t = lambda t: np.array([[1], [0]])
    C_t = lambda t: np.array([[1, 0]])
    Q_t = lambda t: np.eye(2)
    P = np.zeros((2,2))
    R_t = lambda t: np.eye(1)
    v_t_cov = lambda t: np.zeros((2,2))
    w_t_cov = lambda t: np.eye(1)
    x_0 = np.array([0, 0])
    time_horizon = 200
    sys = LinearZeroMeanGaussianSystem(
        A_t, B_t, C_t, Q_t, P, R_t, v_t_cov, w_t_cov,
        time_horizon=time_horizon
    )
    sys.state = x_0

    x = x_0
    for t in range(100):
        u = np.random.randn(1)
        sys.forward(u)
        x = A_t(t) @ x + B_t(t) @ u
        np.testing.assert_array_almost_equal(sys.state, x)

    # Costs
    with pytest.raises(Exception): sys.add_terminal_cost()

    # Access rights
    with pytest.raises(Exception): sys.time_horizon = 7
    with pytest.raises(Exception): sys.accumulated_cost = 8
    with pytest.raises(Exception): sys.state[0] = 33
    with pytest.raises(Exception): sys.state[0] *= 2
    with pytest.raises(Exception): sys.state[0] = "cat"
    with pytest.raises(Exception): sys.state[0] = [1, 2]
    with pytest.raises(Exception): sys.state[0] = 3
    with pytest.raises(Exception): sys.state[0] = np.array([1, 2, 3])
    with pytest.raises(Exception): sys.state[0] = np.array([[1, 2]])
    sys.set_state(None)
    sys.state = None
    sys.set_state(np.array([1, 2]))
    sys.state = np.array([1,2])

    # Observations
    sys.reset(x_0)
    sys.observe()
    with pytest.raises(Exception): sys.observe()
    with pytest.raises(Exception): sys.observe()
    sys.observe(bypass_onetime_observation=True)

def test_autonomous_LTI():

    # Autonomous LTI deterministic system (1)
    A = np.array([[0.9, 0.2],
                  [-0.1, 0.8]])
    B = np.array([[0], [0]])
    Q = np.array([[1, 0], [0, 2]])
    P = Q
    x_0 = np.array([1, 1])
    time_horizon = 10

    system = LTISystem(A=A, B=B, Q=Q, P=P, time_horizon=time_horizon)
    controller = ConstantController(control_input=0)

    simulation = Simulation(system, controller, x_0)
    episode = simulation.run_episode()
    assert abs(episode.total_cost - 12.83064) < 1e-4

    # Autonomous LTI deterministic system (2)
    # MPC @ETH: Week 3 Exercise 1.2 J_0 = 96.3287 (missing 1 timestep...)
    A = np.array([[0.995, 0.099],
                  [-0.099, 0.985]])
    B = np.array([[0], [0]])
    Q = np.array([[2, 0], [0, 1]])
    P = Q
    x_0 = np.array([1, 0])
    time_horizon = 99

    system = LTISystem(A=A, B=B, Q=Q, P=P, time_horizon=time_horizon)
    controller = ConstantController(control_input=0)

    simulation = Simulation(system, controller, x_0)
    episode = simulation.run_episode()
    assert abs(episode.total_cost - 96.3287) < 1e-3

@pytest.mark.slow
def test_expected_cost_of_linear_system():
    # LTI system with noisy dynamics and linear controller
    # @Nicolas' and Antonio's LQG paper: Motivating example
    A = -1
    B = 1
    Q = 0
    P = 1
    R = 0.5
    T = 2
    x_0 = 0

    # Process noise distributions (can be freely chosen)
    v_0, v_1 = 0, 0 # enforce zero-mean
    V_0, V_1 = 3, 5

    # Linear controller
    K_0, K_1 = 1, 4
    q_0, q_1 = 3, 5
    controller = AffineController(
        F_t=lambda t: K_0 if t == 0 else K_1,
        q_t=lambda t: q_0 if t == 0 else q_1
    )

    system = LinearZeroMeanGaussianSystem.from_lists(
        A_t=[A,A],
        B_t=[B,B],
        C_t=[1,1],
        Q_t=[Q,Q],
        P=P,
        R_t=[R, R],
        v_t_cov=[V_0, V_1],
        w_t_cov=[0, 0],
        time_horizon=T,
    )

    simulation = Simulation(system, controller, x_0)
    episodes = simulation.run_n_episodes(int(1e5))

    expected_cost = (K_1 - 1)**2 * V_0 + V_1 \
          + ((K_1 -1) * (q_0 + v_0) + (q_1 + v_1))**2 \
          + 0.5 * (K_1**2 * V_0 + q_0**2 + (K_1 * (q_0 + v_0) + q_1)**2)

    # Likely to succeed
    assert abs(episodes.average_total_cost - expected_cost) < 10
