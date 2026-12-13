# NumPy
import numpy as np

# Python
from pathlib import Path

# DR-LQG
from drlqg import InfiniteTimeHorizon

# Utils
from alutils import Color

CONFIG_PENDULUM = \
    Path(__file__).parent.parent.parent.parent / "config" / "pendulum"

# Default pendulum config
DEFAULT_CONFIG = {
    "physical": {
        "mass_cart": 1.0,  # Mass of the cart [kg]
        "mass_pendulum": 0.1,  # Mass of the pendulum [kg]
        "b_cart": 0.1,  # Coefficient of friction for the cart [N/m*s]
        "l": 0.5,  # Distance from the pivot to the pendulum's center of mass [m]
        "I": 0.006,  # Pendulum inertia [kg*m^2]
        "g": 9.81,  # Gravitational acceleration [m/s^2]
    },
    "simulation": {
        "timestep": 0.03333333333333333,  # System timestep [s]
        "integration": "rk4",  # Integration method (euler | rk4)
        "time_horizon": InfiniteTimeHorizon,  # Simulation time horizon [timesteps]
    },
    "cost": {
        "Q": np.array([[1, 0, 0, 0],
                       [0, 1, 0, 0],
                       [0, 0, 10, 0],
                       [0, 0, 0, 1]]),
        "R_u": 0.01,
    },
    "observation": {
        "perfect_state_information": False,  # Perfect state information (True | False)
    },
    "disturbances": {
        "v_cov": np.array([[0.01, 0, 0, 0],
                           [0, 0.01, 0, 0],
                           [0, 0, 0.01, 0],
                           [0, 0, 0, 0.01]]),  # Process noise covariance (4, 4) matrix
        "w_cov": np.array([[0.1, 0],
                           [0, 0.1]])  # Measurement noise covariance (2, 2) matrix
    }
}

COLOR_CART = Color("#1100FF")
COLOR_PENDULUM = Color("#0B7407")
COLOR_FORCE = Color("#AA2800")
