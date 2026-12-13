# NumPy
import numpy as np

# Python
from pathlib import Path
from tqdm import tqdm
import argparse

# DR-LQG
from drlqg.simulation import Simulation
from drlqg.controllers import LQRController, LQGController
from drlqg.distributions import Normal
from drlqg.utils import OUT_FOLDER

# DR-LQG Pendulum
from drlqg.examples.pendulum.plot.plot import plot_pendulum
from drlqg.examples.pendulum import InvertedPendulum
from drlqg.examples.pendulum.linearized_inverted_pendulum import \
    LinearizedInvertedPendulum

# Utils
from alutils import get_logger
logger = get_logger(__name__)

# Logging level
import logging
logging.basicConfig(level=logging.INFO)

# Argument parser
parser = argparse.ArgumentParser(description="Pedulum Plots")
parser.add_argument("--test", action="store_true",
                    help="Run in test mode (fewer runs).")
args = parser.parse_args()

# Setup progress bar
N_PLOTS = 4
progress_bar = tqdm(total=N_PLOTS, desc="Generating plots", unit="plot")

# Simulation parameters
SYSTEM_TIMESTEP = 1/120
MAX_SIMULATION_TIME = 40
OPEN_BROWSER = False
N_EPISODES = 100 if not args.test else 2
INITIAL_STATE = np.array([0, 0, np.deg2rad(5)**2, 0])

# Check if the output folder exists
if not OUT_FOLDER.exists():
    logger.error(f"Output folder '{OUT_FOLDER}' does not exist.")
    raise FileNotFoundError(f"Output folder '{OUT_FOLDER}' does not exist.")

# Perfect state information noisy dynamics
pendulum_psi_nd = LinearizedInvertedPendulum(
    dt=SYSTEM_TIMESTEP, perfect_state_information=True
)

# Imperfect state information noisy dynamics
pendulum_isi_nd = LinearizedInvertedPendulum(dt=SYSTEM_TIMESTEP)

# Perfect state information deterministic dynamics
pendulum_psi_dd = LinearizedInvertedPendulum(
    dt=SYSTEM_TIMESTEP,
    perfect_state_information=True,
    cov_v=np.zeros((4, 4)),
)

# Imperfect state information determinstic dynamics
pendulum_isi_dd = LinearizedInvertedPendulum(
    dt=SYSTEM_TIMESTEP,
    cov_v=np.zeros((4, 4)),
)

# Pick initial state
INITIAL_STATE = np.array([0, 0, np.deg2rad(20), 0])
INITIAL_STATE_COV = np.eye(4) / 1e3

# Plot n°1: LQR - Perfect state information and deterministic dynamics
controller = LQRController(pendulum_psi_dd)
simulation = Simulation(pendulum_psi_dd, controller, INITIAL_STATE)
plot_pendulum(
    simulation,
    title = "Pendulum: LQR - Perfect state information - Deterministic dynamics",
    output_html = OUT_FOLDER / "pendulum_psi_dd_lqr.html",
    max_simulation_time=MAX_SIMULATION_TIME,
    open_browser=OPEN_BROWSER,
    n_episodes=N_EPISODES
)
progress_bar.update(1)

# Plot n°2: LQG - Imperfect state information and noisy dynamics
controller = LQGController(
    pendulum_isi_nd, Normal(INITIAL_STATE, INITIAL_STATE_COV)
)
simulation = Simulation(pendulum_isi_nd, controller, INITIAL_STATE)
plot_pendulum(
    simulation,
    title = "Pendulum: LQG - Imperfect state information - Noisy dynamics",
    output_html = OUT_FOLDER / "pendulum_isi_nd_lqg.html",
    max_simulation_time=MAX_SIMULATION_TIME,
    open_browser=OPEN_BROWSER,
    n_episodes=N_EPISODES
)
progress_bar.update(1)

# Plot n°3: LQG - Actual system and same used by the controller
pendulum = None # avoid confusion
pendulum_actual = LinearizedInvertedPendulum(
    dt=SYSTEM_TIMESTEP,
    std_process_wrt_time_x = 3,
    std_process_wrt_time_x_dot = 3,
    std_process_wrt_time_theta = np.deg2rad(40),
    std_process_wrt_time_theta_dot = np.deg2rad(40),
    std_measurement_x = 1,
    std_measurement_theta = np.deg2rad(8),
)
controller = LQGController(
    pendulum_actual, Normal(INITIAL_STATE, INITIAL_STATE_COV)
)
simulation = Simulation(pendulum_actual, controller, INITIAL_STATE)
plot_pendulum(
    simulation,
    title="Pendulum: LQG - Actual system and same used by the controller",
    output_html=OUT_FOLDER / "pendulum_actual.html",
    max_simulation_time=MAX_SIMULATION_TIME,
    open_browser=OPEN_BROWSER,
    n_episodes=N_EPISODES
)
progress_bar.update(1)

# Plot n°4: LQG - Difference between the actual system and the system used by
#                 the controller
pendulum = None # avoid confusion
pendulum_actual = LinearizedInvertedPendulum(
    dt=SYSTEM_TIMESTEP,
    std_process_wrt_time_x = 3,
    std_process_wrt_time_x_dot = 3,
    std_process_wrt_time_theta = np.deg2rad(40),
    std_process_wrt_time_theta_dot = np.deg2rad(40),
    std_measurement_x = 1,
    std_measurement_theta = np.deg2rad(8),
)

pendulum_for_controller = LinearizedInvertedPendulum(
    dt=SYSTEM_TIMESTEP,
    std_process_wrt_time_x = 0.02,
    std_process_wrt_time_x_dot = 0.02,
    std_process_wrt_time_theta = np.deg2rad(1.5),
    std_process_wrt_time_theta_dot = np.deg2rad(1.5),
    std_measurement_x = 0.02,
    std_measurement_theta = np.deg2rad(0.9),
)
controller = LQGController(
    pendulum_for_controller, Normal(INITIAL_STATE, INITIAL_STATE_COV)
)
simulation = Simulation(pendulum_actual, controller, INITIAL_STATE)
plot_pendulum(
    simulation,
    title="Pendulum: LQG - Difference between the actual system and the system used by the controller",
    output_html=OUT_FOLDER / "pendulum_actual_vs_controller.html",
    max_simulation_time=MAX_SIMULATION_TIME,
    open_browser=OPEN_BROWSER,
    n_episodes=N_EPISODES
)
progress_bar.update(1)

# Plots have been generated
progress_bar.close()
logger.info(
    f"All plots have been generated successfully. Check the " + \
    f"`{OUT_FOLDER}` folder."
)
