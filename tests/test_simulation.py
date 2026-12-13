# Pytest
import pytest

# NumPy
import numpy as np

# DR-LQG
from drlqg.systems import LTIZeroMeanGaussianSystem, LinearGaussianSystem
from drlqg.controllers import LQRController, HistoryAffineController, \
    ConstantController
from drlqg.simulation import Simulation, Episode, Episodes
from drlqg.distributions import Normal
from drlqg.utils import OUT_FOLDER

def test_simulation():

    system = LTIZeroMeanGaussianSystem(A=0.9, B=1, C=1, Q=1, P=7, R=1,
                                       v_cov=0, w_cov=0, time_horizon=20)

    controller = LQRController(system)
    simulation = Simulation(system, controller, init_state=np.array([8]))

    # Not synchronized
    u = controller(system.state)
    with pytest.raises(Exception): simulation.step()

    # Synchronized
    system.forward(u)
    simulation.step()

    # Timestep check
    assert simulation.timestep == 2
    assert system.timestep == 2
    assert controller.timestep == 2

@pytest.mark.slow
def test_simulation_initial_state():

    # Random seed
    np.random.seed(0)

    A = 1.8
    system = LTIZeroMeanGaussianSystem(
        A=A, B=0, C=0, Q=0, P=1, R=10, v_cov=0, w_cov=0, time_horizon=1
    )

    controller = ConstantController(np.array([0]))

    mu, std = 3, 5
    initial_state_distribution = Normal(mu, std**2).to_ndarray_distribution()

    simulation = Simulation(
        system, controller, initial_state_distribution
    )
    episodes = simulation.run_n_episodes(10000)

    E_x_4 = 3 * std**4 + 6 * mu**2 * std**2 + mu**4
    mean_test = A**2 * (std**2 + mu**2)
    cov_test = A**4 * E_x_4 - mean_test**2

    assert abs(episodes.average_total_cost - mean_test) < 5
    assert abs(np.std(episodes.total_costs)**2 - cov_test) < 1000

def compare_episode(ep_1: Episode, ep_2: Episode):
    np.testing.assert_array_equal(
        ep_1.states, ep_2.states
    )
    np.testing.assert_array_equal(
        ep_1.observations, ep_2.observations
    )
    np.testing.assert_array_equal(
        ep_1.control_inputs, ep_2.control_inputs
    )
    np.testing.assert_array_equal(
        ep_1.disturbances, ep_2.disturbances
    )
    np.testing.assert_array_equal(
        ep_1.stage_costs, ep_2.stage_costs
    )
    np.testing.assert_array_equal(
        ep_1.accumulated_costs, ep_2.accumulated_costs
    )
    np.testing.assert_array_equal(
        ep_1.terminal_cost, ep_2.terminal_cost
    )
    np.testing.assert_array_equal(
        ep_1.time_horizon_reached, ep_2.time_horizon_reached
    )

def compare_episodes(ep_1: Episodes, ep_2: Episodes):
    np.testing.assert_array_equal(
        ep_1.states, ep_2.states
    )
    np.testing.assert_array_equal(
        ep_1.observations, ep_2.observations
    )
    np.testing.assert_array_equal(
        ep_1.control_inputs, ep_2.control_inputs
    )
    np.testing.assert_array_equal(
        ep_1.disturbances, ep_2.disturbances
    )
    np.testing.assert_array_equal(
        ep_1.stage_costs, ep_2.stage_costs
    )
    np.testing.assert_array_equal(
        ep_1.accumulated_costs, ep_2.accumulated_costs
    )
    np.testing.assert_array_equal(
        ep_1.terminal_costs, ep_2.terminal_costs
    )
    np.testing.assert_array_equal(
        ep_1.time_horizon_reached, ep_2.time_horizon_reached
    )

    for ep1, ep2 in zip(ep_1, ep_2):
        compare_episode(ep1, ep2)

def test_simulation_import_export():

    n, m, p, T = 5, 3, 2, 15
    system = LinearGaussianSystem.random(n, m, p, T)
    controller = HistoryAffineController.random(n, m, p, T)
    initial_state = Normal.random(n)

    # Temporary file
    temp_file = OUT_FOLDER / "temp.npz"

    # Simulation over full horizon
    simulation = Simulation(system, controller, initial_state)

    episode_1 = simulation.run_episode()

    episode_1.export_npz(temp_file)
    episode_2 = Episode.from_npz(temp_file)

    compare_episode(episode_1, episode_2)

    episodes_1 = simulation.run_n_episodes(20)

    episodes_1.export_npz(temp_file)
    episodes_2 = Episodes.from_npz(temp_file)

    compare_episodes(episodes_1, episodes_2)

    # Simulation with shorter time horizon (i.e., not terminal cost)
    simulation = Simulation(system, controller, initial_state, 5)
    episode_1 = simulation.run_episode()

    episode_1.export_npz(temp_file)
    episode_2 = Episode.from_npz(temp_file)

    compare_episode(episode_1, episode_2)

    episodes_1 = simulation.run_n_episodes(30)

    episodes_1.export_npz(temp_file)
    episodes_2 = Episodes.from_npz(temp_file)

    compare_episodes(episodes_1, episodes_2)
