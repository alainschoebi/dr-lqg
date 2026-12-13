# NumPy
import numpy as np

# Python
import argparse
from pathlib import Path

# DR-LQG
from drlqg.distributions import Normal
from drlqg.systems import LinearSystemCopyWithDisturbances
from drlqg.controllers import ConstantController, PController, LQRController, \
      LQGZeroMeanController
from drlqg.disturbances import StationaryZeroMeanNormalDisturbancesXVW
from drlqg.utils import OUT_FOLDER
from drlqg.tkinter import visualize_tk

# DR-LQG Pendulum
from drlqg.examples.pendulum.inverted_pendulum import InvertedPendulum
from drlqg.examples.pendulum.linearized_inverted_pendulum import \
    LinearizedInvertedPendulum
from drlqg.examples.pendulum.swing_controller import SwingController
from drlqg.examples.pendulum.swing_to_lqr_controller import \
    SwingToLQRController

# Utils
from alutils import get_logger
logger = get_logger(__name__)

# Logging
import logging
logging.basicConfig(level=logging.INFO)

# Argument parser
parser = argparse.ArgumentParser(description="Pedulum Visualization")
parser.add_argument("--test", action="store_true",
                    help="Run in test mode (auto-close window).")
args = parser.parse_args()

# System timestep
SYSTEM_TIMESTEP = 1/30
FPS = 30

cov_v = InvertedPendulum.build_process_covariance(
    std_process_wrt_time_x=0.1,
    std_process_wrt_time_x_dot=0.1,
    std_process_wrt_time_theta=np.deg2rad(5),
    std_process_wrt_time_theta_dot=np.deg2rad(5),
    dt=SYSTEM_TIMESTEP,
)

cov_w = InvertedPendulum.build_measurement_covariance(
    std_measurement_x=0.01,
    std_measurement_theta=np.deg2rad(1),
)

# Linear, perfect state information, noisy dynamics
pendulum_psi_nd = LinearizedInvertedPendulum(
    cov_v=cov_v,
    perfect_state_information=True,
    dt=SYSTEM_TIMESTEP,
)

# Linear, imperfect state information, noisy dynamics
pendulum_isi_nd = LinearizedInvertedPendulum(
    cov_v=cov_v,
    cov_w=cov_w,
    dt=SYSTEM_TIMESTEP,
)

# Linear, perfect state information, deterministic dynamics
pendulum_psi_dd = LinearizedInvertedPendulum(
    cov_v=np.zeros((4, 4)),
    perfect_state_information=True,
    dt=SYSTEM_TIMESTEP,
)

# Linear, imperfect state information, deterministic dynamics
pendulum_isi_dd = LinearizedInvertedPendulum(
    cov_v=np.zeros((4, 4)),
    cov_w=cov_w,
    dt=SYSTEM_TIMESTEP,
)

# Non-linear, perfect state information, noisy dynamics
non_linear_pendulum_psi_nd = InvertedPendulum(
    cov_v=cov_v,
    perfect_state_information=True,
    dt=SYSTEM_TIMESTEP,
)

# Non-linear, imperfect state information, noisy dynamics
non_linear_pendulum_isi_nd = InvertedPendulum(
    cov_v=cov_v,
    cov_w=cov_w,
    dt=SYSTEM_TIMESTEP,
)

# Non-linear, perfect state information, deterministic dynamics
non_linear_pendulum_psi_dd = InvertedPendulum(
    cov_v=np.zeros((4, 4)),
    perfect_state_information=True,
    dt=SYSTEM_TIMESTEP,
)

# Non-linear, imperfect state information, deterministic dynamics
non_linear_pendulum_isi_dd = InvertedPendulum(
    cov_v=np.zeros((4, 4)),
    cov_w=cov_w,
    dt=SYSTEM_TIMESTEP,
)

non_linear_v_low_w_high = InvertedPendulum.from_yaml(
    "config/pendulum/v_low_w_high.yaml"
)

linear_v_low_w_high = LinearizedInvertedPendulum.from_inverted_pendulum(
    non_linear_v_low_w_high,
)

non_linear_v_high_w_low = InvertedPendulum.from_yaml(
    "config/pendulum/v_high_w_low.yaml"
)

linear_v_high_w_low = LinearizedInvertedPendulum.from_inverted_pendulum(
    non_linear_v_high_w_low,
)

# Initial states
CENTER_0 = np.array([0, 0, 0, 0])
LEFT_001 = np.array([0, 0, np.deg2rad(0.01), 0])
LEFT_5 = np.array([0, 0, np.deg2rad(5), 0])
RIGHT_5 = np.array([0, 0, np.deg2rad(-5), 0])
LEFT_20 = np.array([0, 0, np.deg2rad(20), 0])
LEFT_50 = np.array([0, 0, np.deg2rad(50), 0])
LEFT_150 = np.array([0, 0, np.deg2rad(150), 0])
LEFT_175 = np.array([0, 0, np.deg2rad(175), 0])
RIGHT_20 = np.array([0, 0, np.deg2rad(-20), 0])
NORMAL_0_5 = Normal(np.zeros(4), np.diag([0, 0, np.deg2rad(5)**2, 0]))
NORMAL_0_10 = Normal(np.zeros(4), np.diag([0, 0, np.deg2rad(10)**2, 0]))
INIT_STATE_COV = np.eye(4) / 1e3
initial_states = {
    "Center (0°)": CENTER_0,
    "Left (0.01°)": LEFT_001,
    "Left (5°)": LEFT_5,
    "Left (20°)": LEFT_20,
    "Left (50°)": LEFT_50,
    "Left (150°)": LEFT_150,
    "Left (175°)": LEFT_175,
    "Right (5°)": RIGHT_5,
    "Right (20°)": RIGHT_20,
    "Normal (0, 5°^2)": NORMAL_0_5,
    "Normal (0, 10°^2)": NORMAL_0_10,
}

basic_controllers = {
    "Zero": ConstantController(np.array([0])),
    "Left": ConstantController(np.array([-1])),
    "Right": ConstantController(np.array([1])),
}

lqg_isi_nd_controllers = {
    "LQG - Center (0°)": LQGZeroMeanController(
        pendulum_isi_nd, Normal(CENTER_0, INIT_STATE_COV)
    ),
    "LQG - Left (5°)": LQGZeroMeanController(
        pendulum_isi_nd, Normal(LEFT_5, INIT_STATE_COV)
    ),
    "LQG - Left (20°)": LQGZeroMeanController(
        pendulum_isi_nd, Normal(LEFT_20, INIT_STATE_COV)
    ),
    "LQG - Left (150°)": LQGZeroMeanController(
        pendulum_isi_nd, Normal(LEFT_150, INIT_STATE_COV)
    ),
}

lqg_isi_dd_controllers = {
    "LQG - Center (0°)": LQGZeroMeanController(
        pendulum_isi_dd, Normal(CENTER_0, INIT_STATE_COV)
    ),
    "LQG - Left (5°)": LQGZeroMeanController(
        pendulum_isi_dd, Normal(LEFT_5, INIT_STATE_COV)
    ),
    "LQG - Left (20°)": LQGZeroMeanController(
        pendulum_isi_dd, Normal(LEFT_20, INIT_STATE_COV)
    ),
    "LQG - Left (150°)": LQGZeroMeanController(
        pendulum_isi_dd, Normal(LEFT_150, INIT_STATE_COV)
    ),
}

swing_controller = SwingController(non_linear_pendulum_isi_nd)
swing_to_lqr_controller = SwingToLQRController(non_linear_pendulum_isi_nd)
swing_controllers = {
    "Swing": swing_controller,
    "Swing to LQR": swing_to_lqr_controller,
}

# Import robust LQG controllers
try:
    worst_case_disturbances = \
        StationaryZeroMeanNormalDisturbancesXVW.from_npz(
            filename=OUT_FOLDER / "experiment_4" / "temp" / "fw_worst_case_disturbances_r_x_0_r_v_0.062_r_w_0.11_T_98_n_iterations_50.npz"
        )
    system_v_w = LinearSystemCopyWithDisturbances(
        linear_v_high_w_low,
        worst_case_disturbances.v_t,
        worst_case_disturbances.w_t
    )
    robust_policy = LQGZeroMeanController(
        system_v_w, worst_case_disturbances.x
    )
    robust_controllers = {
        "Robust LQG (r_v=0.062, r_w=0.11, T=98)": robust_policy,
    }
except FileNotFoundError:
    robust_controllers = {}

# Systems
pendulums = {
    "Non-linear (v low/w high) (isi, nd)": {
        "system": non_linear_v_low_w_high,
        "timestep": non_linear_v_low_w_high.dt,
        "controllers": basic_controllers | {
            "LQG (v low/w high) - Normal(0, 5°^2)": LQGZeroMeanController(
                linear_v_low_w_high, NORMAL_0_5
            ),
            "LQG (v high/w low) - Normal(0, 5°^2)": LQGZeroMeanController(
                linear_v_high_w_low, NORMAL_0_5
            ),
        },
        "initial_states": initial_states
    },
    "Non-linear (v high/w low) (isi, nd)": {
        "system": non_linear_v_high_w_low,
        "timestep": non_linear_v_high_w_low.dt,
        "controllers": basic_controllers | {
            "LQG (v low/w high) - Normal(0, 5°^2)": LQGZeroMeanController(
                linear_v_low_w_high, NORMAL_0_5
            ),
            "LQG (v high/w low) - Normal(0, 5°^2)": LQGZeroMeanController(
                linear_v_high_w_low, NORMAL_0_5
            ),
        } | robust_controllers,
        "initial_states": initial_states
    },
    "Linearized (psi, dd)": {
        "system": pendulum_psi_dd,
        "timestep": SYSTEM_TIMESTEP,
        "controllers": basic_controllers | {
            "P": PController(P=np.array([[0, 0, -10, 0]])),
            "LQR": LQRController(pendulum_psi_nd),
        },
        "initial_states": initial_states
    },
    "Linearized (isi, nd)": {
        "system": pendulum_isi_nd,
        "timestep": SYSTEM_TIMESTEP,
        "controllers": basic_controllers | {
            "P": PController(P=np.array([[0, -10]])),
        } | lqg_isi_nd_controllers \
          | robust_controllers,
        "initial_states": initial_states
    },
    "Linearized (psi, nd)": {
        "system": pendulum_psi_nd,
        "timestep": SYSTEM_TIMESTEP,
        "controllers": basic_controllers | {
            "P": PController(P=np.array([[0, 0, -10, 0]])),
            "LQR": LQRController(pendulum_psi_nd),
        },
        "initial_states": initial_states
    },
    "Linearized (isi, dd)": {
        "system": pendulum_isi_dd,
        "timestep": SYSTEM_TIMESTEP,
        "controllers": basic_controllers | {
            "P": PController(P=np.array([[0, -10]])),
        } | lqg_isi_dd_controllers,
        "initial_states": initial_states
    },
    "Non-linear (psi, nd)": {
        "system": non_linear_pendulum_psi_nd,
        "timestep": SYSTEM_TIMESTEP,
        "controllers": basic_controllers | {
            "P": PController(P=np.array([[0, 0, -10, 0]])),
            "LQR": LQRController(pendulum_psi_nd),
        } | swing_controllers,
        "initial_states": initial_states
    },
    "Non-linear (isi, nd)": {
        "system": non_linear_pendulum_isi_nd,
        "timestep": SYSTEM_TIMESTEP,
        "controllers": basic_controllers | {
            "P": PController(P=np.array([[0, -10]])),
        } | lqg_isi_nd_controllers \
          | robust_controllers,
        "initial_states": initial_states
    },
    "Non-linear (psi, dd)": {
        "system": non_linear_pendulum_psi_dd,
        "timestep": SYSTEM_TIMESTEP,
        "controllers": basic_controllers | {
            "P": PController(P=np.array([[0, 0, -10, 0]])),
            "LQR": LQRController(pendulum_psi_nd),
        } | swing_controllers,
        "initial_states": initial_states
    },
    "Non-linear (isi, dd)": {
        "system": non_linear_pendulum_isi_dd,
        "timestep": SYSTEM_TIMESTEP,
        "controllers": basic_controllers | {
            "P": PController(P=np.array([[0, -10]])),
        } | lqg_isi_dd_controllers,
        "initial_states": initial_states
    },
}

# Visualize the pendulum
visualize_tk(pendulums, title="Inverted Pendulum", FPS=FPS,
             only_testing=args.test)
