from __future__ import annotations

# Tying
from typing import Optional, Literal, cast, Dict, overload

# NumPy
import numpy as np
from numpy.typing import NDArray

# Python
from pathlib import Path
import copy

# Plotly
import plotly.graph_objects as go

# YAML
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap

# Tkinter
import tkinter as tk

# DR-LQG
from drlqg import TimeHorizon, Vector
from drlqg.distributions import Normal
from drlqg.systems import System
from drlqg.simulation import Episodes
from drlqg.utils.decorators import no_inheritance_method, \
    no_inheritance_classmethod

# DR-LQG Pendulum
from drlqg.examples.pendulum.config import DEFAULT_CONFIG, COLOR_CART, \
    COLOR_PENDULUM, COLOR_FORCE

# Utils
from alutils import get_logger, RuntimeUnreachableError, Number, Color
from alutils.optimization import rk4_step
from alutils.config import update_config_dict
logger = get_logger(__name__)

class InvertedPendulum(System[NDArray, NDArray, NDArray, NDArray]):
    """
    Non-linear inverted pendulum system with state:
       [x, x_dot, theta, theta_dot]
    where:
    - x:         position of the cart [m]
    - x_dot:     velocity of the cart [m/s]
    - theta:     counterclockwise angle of the pendulum [rad] where 0 is upright
    - theta_dot: angular velocity of the pendulum [rad/s]

    Source: https://ctms.engin.umich.edu/CTMS/index.php?example=InvertedPendulum&section=SystemModeling
    Note: in the above reference, the angle phi corresponds to the theta here.
    """
    INTEGRATION_METHODS = ["euler_forward", "euler_sympletic", "rk4"]
    X = 0
    X_DOT = 1
    THETA = 2
    THETA_DOT = 3
    EXPLODED_STATE = np.array([0, 0, -np.pi, 0])

    def __init__(
            self,
            *,
            config: Optional[Dict] = None,
            m_c: Optional[float] = None,
            m_p: Optional[float] = None,
            b_cart: Optional[float] = None,
            l: Optional[float] = None,
            I: Optional[float] = None,
            g: Optional[float] = None,
            dt: Optional[float] = None,
            Q: Optional[NDArray] = None,
            Q_x: Optional[float] = None,
            Q_theta: Optional[float] = None,
            R_u: Optional[float] = None,
            cov_v: Optional[NDArray] = None,
            std_process_wrt_time_x: Optional[float] = None,
            std_process_wrt_time_x_dot: Optional[float] = None,
            std_process_wrt_time_theta: Optional[float] = None,
            std_process_wrt_time_theta_dot: Optional[float] = None,
            cov_w: Optional[NDArray] = None,
            std_measurement_x: Optional[float] = None,
            std_measurement_theta: Optional[float] = None,
            integration: Optional[Literal[
                    "euler_forward", "euler_sympletic", "rk4"
                ]] = None,
            perfect_state_information: Optional[bool] = None,
            time_horizon: Optional[TimeHorizon] = None,
        ):
        """
        Optional Inputs
        - theta_0:     `float` initial angle of the pendulum [rad]
        - theta_dot_0: `float` initial angular velocity of the pendulum [rad/s]
        - x_0:         `float` initial position of the cart [m]
        - x_dot_0:     `float` initial velocity of the cart [m/s]
        - m_c:         `float` mass of the cart [kg]
        - m_p:         `float` mass of the pendulum [kg]
        - b_cart:      `float` coefficient of friction for the cart [N/m*s]
        - l:           `float` distance form the pivot to the pendulum's center
                       of mass [m]
        - I:           `float` inertia of the pendulum with respect to to the
                       pivot [kg*m^2]
        - g:           `float` acceleration due to gravity [m/s^2]
        - dt:          `float` sampling time [s]
        - Q:           `NDArray` cost matrix for the state [4, 4]
        - Q_x:         `float` weight for the cart position in the cost function
        - Q_theta:     `float` weight for the pendulum angle in the cost
                       function
        - R_u:         `float` weight for the control input in the cost function
        - cov_v:       `NDArray(4, 4)` covariance matrix for the process noise
        - std_process_wrt_time_x: `float` standard deviation of the process
                                  noise per time unit for x [m/s]
        - std_process_wrt_time_x_dot: `float` standard deviation of the process
                                      noise per time unit for x_dot [m/s^2]
        - std_process_wrt_time_theta: `float` standard deviation of the process
                                      noise per time unit for theta [rad/s]
        - std_process_wrt_time_theta_dot: `float` standard deviation of the
                                          process noise per time unit for
                                          theta_dot [rad/s^2]
        - cov_w:                `NDArray(2, 2)` covariance matrix for the
                                measurement noise
        - std_measurement_x:     `float` standard deviation of the measurement
                                 noise for x [m]
        - std_measurement_theta: `float` standard deviation of the measurement
                                 noise for theta [rad]
        - integration:           `str` integration method to use. Can be
                                 - "euler_forward",
                                 - "euler_sympletic",
                                 - "rk4".
        - perfect_state_information: `bool` if True, the system will provide
                                     observations with perfect and full state
                                     information. If False, only the cart
                                     position `x` and the pendulum angle `theta`
                                     are observed with noise. Default is False.
        """
        # Default config
        config_default = DEFAULT_CONFIG

        # If config is provided, use it
        config_chosen = {}
        if config is not None:
            if not isinstance(config, dict):
                raise TypeError(
                    "The `config` parameter must be a dictionary."
                )
            config_chosen = config

        # If config is not provided, rely on the other parameters
        else:
            # State stage cost matrix Q
            if Q_x is None and Q_theta is None and Q is not None:
                if not Q.shape == (4, 4):
                    raise ValueError(
                        "If `Q` is provided, it must be a NumPy 4x4 array."
                    )
                Q = Q
            elif Q_x is not None and Q_theta is not None and Q is None:
                Q = np.diag([Q_x, 0, Q_theta, 0])
            # Default values
            elif all(x is None for x in [Q_x, Q_theta, Q]):
                Q = None
            else:
                raise ValueError(
                    "Either `Q`, or both `Q_x` and `Q_theta` must be provided. "
                    "Alternatively, if they are all None, default values will "
                    "be used."
                )

            # Observation matrix C and measurement noise w
            if perfect_state_information:
                if std_measurement_x is not None or \
                std_measurement_theta is not None or \
                cov_w is not None:
                    raise ValueError(
                        "If `perfect_state_information` is True, no "
                        "measurement noise can be provided, i.e., `cov_w`, "
                        "`std_measurement_x` and `std_measurement_theta` must "
                        "be None."
                    )
                self._C = np.eye(4)
                self._w = Normal(np.zeros(4), np.zeros((4, 4)))
            else:
                self._C = np.array([[1, 0, 0, 0], [0, 0, 1, 0]])

                if std_measurement_x is None and \
                std_measurement_theta is None and \
                cov_w is not None:
                    pass
                elif std_measurement_x is not None and \
                    std_measurement_theta is not None and cov_w is None:
                    cov_w = InvertedPendulum.build_measurement_covariance(
                        std_measurement_x, std_measurement_theta
                    )
                # Default values
                elif all(x is None for x in [
                    std_measurement_x, std_measurement_theta, cov_w
                ]):
                    cov_w = None
                else:
                    raise ValueError(
                        "Either `cov_w` or both `std_measurement_x` and "
                        "`std_measurement_theta` must be provided. "
                        "Alternatively, if they are all None, default values "
                        "will be used."
                    )

            # Process noise v
            if all(std is None for std in [
                std_process_wrt_time_x, std_process_wrt_time_x_dot,
                std_process_wrt_time_theta, std_process_wrt_time_theta_dot
            ]) and cov_v is not None:
                pass
            elif all(std is not None for std in [
                std_process_wrt_time_x, std_process_wrt_time_x_dot,
                std_process_wrt_time_theta, std_process_wrt_time_theta_dot
            ]) and cov_v is None:
                if dt is None:
                    raise ValueError(
                        "If `std_process_wrt_time_x`, "
                        "`std_process_wrt_time_x_dot`, "
                        "`std_process_wrt_time_theta` and "
                        "`std_process_wrt_time_theta_dot` are provided, "
                        "`dt` must also be provided."
                    )
                cov_v = InvertedPendulum.build_process_covariance(
                    cast(float, std_process_wrt_time_x),
                    cast(float, std_process_wrt_time_x_dot),
                    cast(float, std_process_wrt_time_theta),
                    cast(float, std_process_wrt_time_theta_dot),
                    dt
                )
            # Default values
            elif all(x is None for x in [
                std_process_wrt_time_x, std_process_wrt_time_x_dot,
                std_process_wrt_time_theta, std_process_wrt_time_theta_dot, cov_v
            ]):
                cov_v = None
            else:
                raise ValueError(
                    "Either `cov_v` or all of the process noise standard "
                    "deviations must be provided. Alternatively, if they are "
                    "all None, default values will be used."
                )

            # Build dictionnary of chosen parameters
            config_chosen = {
                "physical": {
                    "mass_cart": m_c,
                    "mass_pendulum": m_p,
                    "b_cart": b_cart,
                    "l": l,
                    "I": I,
                    "g": g,
                },
                "simulation": {
                    "timestep": dt,
                    "integration": integration,
                    "time_horizon": time_horizon,
                },
                "cost": {
                    "Q": Q,
                    "R_u": R_u,
                },
                "observation": {
                    "perfect_state_information": perfect_state_information,
                },
                "disturbances": {
                    "v_cov": cov_v,
                    "w_cov": cov_w,
                },
            }

            # Filter out keys with None values from chosen kwargs
            def filter_none_values(
                config: Dict[str, Optional[object]]
            ) -> Dict[str, object]:
                c = {}
                for k, v in config.items():
                    if v is not None:
                        if isinstance(v, dict):
                            c[k] = filter_none_values(v)
                        else:
                            c[k] = v
                return c
            config_chosen = filter_none_values(config_chosen)

        # Copy default config
        config = cast(Dict, copy.deepcopy(config_default))

        # Complete the default config with the chosen parameters
        update_config_dict(config, config_chosen, config_default)

        super().__init__(time_horizon=config["simulation"]["time_horizon"])

        # Phyiscal
        self.m_c: float = config["physical"]["mass_cart"]
        self.m_p: float = config["physical"]["mass_pendulum"]
        self.b_cart: float = config["physical"]["b_cart"]
        self.l: float = config["physical"]["l"]
        self.I: float = config["physical"]["I"]
        self.g: float = config["physical"]["g"]
        self.b_pivot: float = 0 # friction at the pivot is not modeled

        # Simulation
        self.__dt: float = config["simulation"]["timestep"]
        self.integration: bool = config["simulation"]["integration"]
        if self.integration not in InvertedPendulum.INTEGRATION_METHODS:
            raise NotImplementedError(
                f"Integration method `{self.integration}` not implemented. " + \
                f"Please use {InvertedPendulum.INTEGRATION_METHODS}."
            )

        # Cost
        self._Q: NDArray = config["cost"]["Q"]
        self.R_u: float = config["cost"]["R_u"]

        # Observation
        self.perfect_state_information = \
            config["observation"]["perfect_state_information"]
        if self.perfect_state_information:
            self._C = np.eye(4)
            self._w = Normal(np.zeros(4), np.zeros((4, 4)))
        else:
            self._C = np.array([[1, 0, 0, 0], [0, 0, 1, 0]])
            self._w = Normal(np.zeros(2), config["disturbances"]["w_cov"])

        # Disturbances
        self._v = Normal(np.zeros(4), config["disturbances"]["v_cov"])

        # Exploded
        self.__exploded = False

    # Reset
    def reset(self, initial_state: Optional[NDArray] = None) -> None:
        """
        Reset the system and set the state to a given initial state.

        Optional inputs
        - initial_state: `State` the initial state to set the system to.
        """
        super().reset(initial_state)
        self.__exploded = False

    @property
    def state_type(self) -> type:
        return np.ndarray

    @property
    def dt(self) -> float:
        """
        `float`: The duration of a timestep in seconds.
        """
        return self.__dt

    @property
    def exploded(self) -> bool:
        """
        `bool`: Whether or not the simulation of the pendulum has exploded.

        In cases where the pendulum falls outside of the allowed state space,
        the simulation is considered to have exploded.
        """
        return self.__exploded

    # Configuration
    def config_dict(self) -> Dict:

        config = {}

        # Physical
        config["physical"] = dict(
            mass_cart=self.m_c,
            mass_pendulum=self.m_p,
            b_cart=self.b_cart,
            l=self.l,
            I=self.I,
            g=self.g,
        )

        # Simulation
        config["simulation"] = dict(
            timestep=self.dt,
            integration=self.integration,
            time_horizon=self.time_horizon,
        )

        # Cost
        config["cost"] = dict(
            Q=self._Q,
            R_u=self.R_u
        )

        # Observation
        config["observation"] = dict(
            perfect_state_information=self.perfect_state_information,
        )

        # Disturbances
        config["disturbances"] = dict(
            v_cov=self._v.cov,
            w_cov=self._w.cov,
        )

        return config

    @no_inheritance_method
    def export_yaml(
            self,
            filename: Path | str,
        ) -> None:
        """
        Export the system parameters to a YAML file.
        """
        # Validate filename
        filename = Path(filename)
        if not filename.suffix == ".yaml":
            raise ValueError("The output file must have a `.yaml` extension.")

        # Get config dictionnary
        config = self.config_dict()
        def dict_to_commented_map(d: Dict) -> CommentedMap:
            if not isinstance(d, dict):
                return d

            commented_map = CommentedMap()
            for key, value in d.items():
                commented_map[key] = dict_to_commented_map(value)
            return commented_map

        # Create a YAML object and a CommentedMap to store the data
        yaml = YAML()
        data = dict_to_commented_map(config)

        # Turn NumPy arrays into lists
        data["cost"]["Q"] = data["cost"]["Q"].tolist()
        data["disturbances"]["v_cov"] = data["disturbances"]["v_cov"].tolist()
        data["disturbances"]["w_cov"] = data["disturbances"]["w_cov"].tolist()

        # Add comments
        # Physical
        data["physical"].yaml_add_eol_comment(
            "Mass of the cart [kg]", "mass_cart"
        )
        data["physical"].yaml_add_eol_comment(
            "Mass of the pendulum [kg]", "mass_pendulum"
        )
        data["physical"].yaml_add_eol_comment(
            "Coefficient of friction for the cart [N/m*s]", "b_cart"
        )
        data["physical"].yaml_add_eol_comment(
            "Distance from the pivot to the pendulum's center of mass [m]", "l"
        )
        data["physical"].yaml_add_eol_comment("Pendulum inertia [kg*m^2]", "I")
        data["physical"].yaml_add_eol_comment(
            "Gravitational acceleration [m/s^2]", "g"
        )

        # Simulation
        data["simulation"].yaml_add_eol_comment(
            "System timestep [s]", "timestep"
        )
        data["simulation"].yaml_add_eol_comment(
            "Integration method (euler_forward | euler_sympletic | rk4)",
            "integration"
        )
        data["simulation"].yaml_add_eol_comment(
            "Simulation time horizon [timesteps]", "time_horizon"
        )

        # Cost
        data["cost"].yaml_add_eol_comment(
            "State stage cost (4, 4) matrix", "Q"
        )
        data["cost"].yaml_add_eol_comment(
            "Control input cost [scalar]", "R_u"
        )

        # Observation
        data["observation"].yaml_add_eol_comment(
            f"Perfect state information (True | False)",
            "perfect_state_information"
        )

        # Disturbances
        data["disturbances"].yaml_add_eol_comment(
            "Process noise covariance (4, 4) matrix", "v_cov"
        )
        data["disturbances"].yaml_add_eol_comment(
            "Measurement noise covariance (2, 2) matrix", "w_cov"
        )

        # Write to file
        with open(filename, "w") as file:
            yaml.dump(data, file)

        return

    @classmethod
    @no_inheritance_classmethod
    def from_yaml(
            cls,
            filename: Path | str,
        ) -> InvertedPendulum:
        """
        Import the pendulum parameters from a YAML file and return an
        InvertedPendulum instance.
        """
        # Validate filename
        filename = Path(filename)
        if not filename.suffix == ".yaml":
            raise ValueError("The input file must have a `.yaml` extension.")

        # Load file
        yaml = YAML()
        with open(filename, "r") as f:
            data = yaml.load(f)

        # Build NumPy arrrays
        data["cost"]["Q"] = np.array(data["cost"]["Q"])
        data["disturbances"]["v_cov"] = np.array(data["disturbances"]["v_cov"])
        data["disturbances"]["w_cov"] = np.array(data["disturbances"]["w_cov"])

        return InvertedPendulum(
            config=data,
        )

    @staticmethod
    def build_process_covariance(
            std_process_wrt_time_x: float,
            std_process_wrt_time_x_dot: float,
            std_process_wrt_time_theta: float,
            std_process_wrt_time_theta_dot: float,
            dt: float,
        ) -> NDArray:
        cov_v = np.zeros((4, 4))
        cov_v[0, 0] = (std_process_wrt_time_x*dt)**2         # x
        cov_v[1, 1] = (std_process_wrt_time_x_dot*dt)**2     # x_dot
        cov_v[2, 2] = (std_process_wrt_time_theta*dt)**2     # theta
        cov_v[3, 3] = (std_process_wrt_time_theta_dot*dt)**2 # theta_dot
        return cov_v

    @staticmethod
    def extract_process_covariance_parameters(
            cov_v: NDArray,
            dt: float,
        ) -> tuple[float, float, float, float]:
        """
        Extract the process noise standard deviations from the covariance
        matrix `cov_v` and the sampling time `dt`.

        Returns
        - std_process_wrt_time_x:         `float` standard deviation along
                                           x [m/s]
        - std_process_wrt_time_x_dot:     `float` standard deviation along
                                           x_dot [m/s^2]
        - std_process_wrt_time_theta:     `float` standard deviation along
                                           theta [rad/s]
        - std_process_wrt_time_theta_dot: `float` standard deviation along
                                           theta_dot [rad/s^2]
        """
        std_process_wrt_time_x = cov_v[0, 0]**0.5 / dt
        std_process_wrt_time_x_dot = cov_v[1, 1]**0.5 / dt
        std_process_wrt_time_theta = cov_v[2, 2]**0.5 / dt
        std_process_wrt_time_theta_dot = cov_v[3, 3]**0.5 / dt
        return (std_process_wrt_time_x, std_process_wrt_time_x_dot,
                std_process_wrt_time_theta, std_process_wrt_time_theta_dot)

    @staticmethod
    def build_measurement_covariance(
            std_measurement_x: float,
            std_measurement_theta: float,
        ) -> NDArray:
        cov_w = np.zeros((2, 2))
        cov_w[0, 0] = std_measurement_x**2 # x
        cov_w[1, 1] = std_measurement_theta**2 # theta
        return cov_w

    @staticmethod
    def extract_measurement_covariance_parameters(
            cov_w: NDArray,
        ) -> tuple[float, float]:
        """
        Extract the measurement noise standard deviations from the covariance
        matrix `cov_w`.

        Returns:
        - std_measurement_x:     `float` standard deviation along x [m]
        - std_measurement_theta: `float` standard deviation along theat [rad]
        """
        std_measurement_x = cov_w[0, 0]**0.5
        std_measurement_theta = cov_w[1, 1]**0.5
        return std_measurement_x, std_measurement_theta

    def _state_derivative(
            self,
            state : NDArray,
            control_input: float
        ) -> NDArray:
        """
        Compute the derivative of the state `(x, x_dot, theta, theta_dot)` with
        respect to time given the current state and the control input. That is,
        compute the state derivative:
            `d/dt (x, x_dot, theta, theta_dot)`
              = `(x_dot, x_ddot, theta_dot, theta_ddot)`.

        Args:
            state (NDArray(4,)): The current state of the system.
            control_input (float): The control input to apply.

        Returns:
            state_derivative (NDArray(4,)): The derivative of the state with
                                            respect to time.
        """

        # Unpack state define force
        x, x_dot, theta, theta_dot = state
        F = control_input

        # Compute the derivatives
        ml = self.m_p * self.l
        mlcostheta = ml * np.cos(theta)
        mlsintheta = ml * np.sin(theta)

        A = np.array([[self.m_c + self.m_p,                  - mlcostheta],
                      [       - mlcostheta, self.I + self.m_p * self.l**2]])

        b = np.array([F - self.b_cart * x_dot - mlsintheta * theta_dot**2,
                                                      mlsintheta * self.g])

        # Note: the A matrix is necessarily invertible
        sol = np.linalg.solve(A, b)
        x_ddot, theta_ddot = sol

        return np.array([x_dot, x_ddot, theta_dot, theta_ddot])

    def _dynamics(
            self,
            control_input: NDArray,
            disturbance: NDArray
        ) -> NDArray:

        if not isinstance(control_input, np.ndarray) or \
           not control_input.shape == (1,):
            raise ValueError(
                "The control input must be a NumPy array with shape (1,)."
            )
        u = float(control_input.item())

        # If exploded, return fixed state
        if self.exploded:
            return InvertedPendulum.EXPLODED_STATE

        # Euler forward integration
        if self.integration == "euler_forward":

            # Compute derivative
            d_state = self._state_derivative(self.state, u)

            # Update state with forward Euler
            new_state = self.state + d_state * self.dt

        # Euler sympletic integration
        elif self.integration == "euler_sympletic":

            # Compute derivatives
            d_state = self._state_derivative(self.state, u)
            _, x_ddot, _, theta_ddot = d_state

            # Unpack state
            x, x_dot, theta, theta_dot = self.state

            # First update the velocities
            x_dot += x_ddot * self.dt
            theta_dot += theta_ddot * self.dt

            # Then update the positions
            x += x_dot * self.dt
            theta += theta_dot * self.dt

            # Build new state
            new_state = np.array([x, x_dot, theta, theta_dot])

        # Runge-Kutta 4th order integration
        elif self.integration == "rk4":

            def f(state: NDArray, t: float) -> NDArray:
                """
                Compute the derivatives of the state
                `(x, x_dot, theta, theta_dot)` at time `t`.
                """
                return self._state_derivative(state, u)

            new_state = rk4_step(f, self.state, 0, self.dt)

        else:
            raise RuntimeUnreachableError()

        # Add process noise to the state
        new_state = new_state + disturbance

        # Check for explosion
        if abs(new_state[InvertedPendulum.X]) > 1e3 or \
           abs(new_state[InvertedPendulum.THETA]) > 40 or \
           abs(control_input) > 1e6:
            logger.debug(
                "State was about to explode. Activating `exploded` flag and "
                "setting state to fixed upside-down pendulum position."
            )
            self.__exploded = True
            return InvertedPendulum.EXPLODED_STATE

        return new_state

    def _disturbance(self, control_input: NDArray) -> NDArray:
        return self._v.sample()

    def _observe(self) -> NDArray:
        return self._C @ self.state + self._w.sample()

    def _stage_cost(
            self,
            control_input: NDArray,
            disturbance: NDArray
        ) -> float:

        if not isinstance(control_input, np.ndarray) or \
           not control_input.shape == (1,):
            raise ValueError(
                "The control input must be a NumPy array with shape (1,)."
            )
        u = float(control_input.item())

        return float(
            self.state @ self._Q @ self.state + self.R_u * u**2
        )

    @staticmethod
    def balancing_metrics(
            episodes: Episodes,
            dt: float,
            *,
            angle_threshold: float = np.deg2rad(90),
        ) -> tuple[NDArray, NDArray, NDArray]:
        """
        Compute balancing metrics including the balancing time, the balancing
        mask and the average cost per second balancing.

        Inputs
        ------
        episodes: `Episodes`
            The episodes to compute the balancing metrics from.
        dt: `float`
            The duration of a timestep in seconds.

        Returns
        -------
        balancing_time: `NDArray(N,)`
            The time in seconds during which the pendulum kept balancing during
            each of the `N` episodes.
        balancing_mask: `NDArray(N, T+1)`
            A boolean mask indicating whether the pendulum was still balancing
            at each timestep of each episode.
        avg_cost_per_second_balancing: `NDArray(N,)`
            The average cost per second while the pendulum was still balancing
            during each of the `N` episodes.
        """
        T = episodes.T
        # Pendulum angle theta
        thetas = episodes.states[:, :, InvertedPendulum.THETA] # (N, T+1)

        # Balancing boolean mask
        balancing_mask = np.abs(thetas) < angle_threshold # (N, T+1)

        # Balancing time in terms of timesteps
        balancing_time = np.argmin(balancing_mask, axis=1) # (N,)

        # Handle cases where the pendulum never falls or started already fallen
        balancing_time[balancing_time == 0] = \
            T * balancing_mask[balancing_time == 0, 0]

        # Turn balancing mask into a "causal" mask
        balancing_mask = np.arange(T + 1) < balancing_time[:, None] # (N, T+1)

        # Convert balancing time from number of timesteps to seconds
        balancing_time = balancing_time * dt # (N,)

        # Average cost per second while balancing
        stage_cost = episodes.stage_costs.copy() # (N, T)
        stage_cost[~balancing_mask[:, 1:]] = 0
        avg_cost_per_second_balancing = \
            stage_cost.sum(axis=-1) / balancing_time

        # Equivalent computational approach (TODO)
        accumulated_cost = episodes.accumulated_costs.copy() # (N, T+1)
        accumulated_cost[~balancing_mask] = 0
        avg_cost_per_second_balancing = \
            accumulated_cost.max(axis=-1) / balancing_time

        return balancing_time, balancing_mask, avg_cost_per_second_balancing

    def compute_balancing_metrics(
            self,
            episodes: Episodes,
            *,
            angle_threshold: float = np.deg2rad(90),
        ) -> tuple[NDArray, NDArray, NDArray]:
        """
        Compute balancing metrics including the balancing time, the balancing
        mask and the average cost per second balancing.

        Inputs
        ------
        self: `InvertedPendulum`
            The inverted pendulum system instance from which to extract the
            time step `dt`.
        episodes: `Episodes`
            The episodes to compute the balancing metrics from.

        Returns
        -------
        balancing_time: `NDArray(N,)`
            The time in seconds during which the pendulum kept balancing during
            each of the `N` episodes.
        balancing_mask: `NDArray(N, T+1)`
            A boolean mask indicating whether the pendulum was still balancing
            at each timestep of each episode.
        avg_cost_per_second_balancing: `NDArray(N,)`
            The average cost per second while the pendulum was still balancing
            during each of the `N` episodes.
        """
        return InvertedPendulum.balancing_metrics(episodes, self.dt)

    def print(
            self,
            control_input: Number | None
        ) -> str:
        x, x_dot, theta, theta_dot = tuple(self.state)
        energy = self.energy()

        u = "None" if control_input is None else f"{float(control_input):.4g}"

        return f"x: {x:.4g} [m]\n" + \
               f"x_dot: {x_dot:.4g} [m/s]\n" + \
               f"θ: {np.rad2deg(theta):.4g} [°]\n" + \
               f"θ_dot: {np.rad2deg(theta_dot):.4g} [°/s]\n" + \
               f"u: {u} [N]\n" + \
               f"E: {energy:.4g} [J]\n" + \
               f"time: {self.timestep * self.dt:.2f} [s]"

    def draw(self, control_input: float, canvas: tk.Canvas) -> None:
        # Parameters
        PIXEL_PER_METER = 600
        # Pendulum length to center of mass (CM) in pixels
        PENDULUM_LENGTH_TO_CM = self.l * PIXEL_PER_METER
        CART_WIDTH, CART_HEIGHT = 100, 40 # in pixels
        WIDTH = float(canvas.cget("width"))
        HEIGHT = float(canvas.cget("height"))
        CART_X_MIDDLE = WIDTH // 2
        GROUND_Y = HEIGHT // 1.5
        CART_X_LEFT = CART_X_MIDDLE - CART_WIDTH // 2
        CART_X_RIGHT = CART_X_MIDDLE + CART_WIDTH // 2
        CART_Y_MIDDLE = GROUND_Y - CART_HEIGHT // 2
        CART_Y_TOP = GROUND_Y - CART_HEIGHT

        # System state
        x, _, theta, _ = tuple(self.state)

        # Clear canvas
        canvas.delete("all")

        # Draw cart
        canvas.create_rectangle(
            CART_X_MIDDLE - CART_WIDTH // 2, GROUND_Y,
            CART_X_MIDDLE + CART_WIDTH // 2, CART_Y_TOP,
            fill=COLOR_CART.hex, outline="black", width=2
        )

        # Draw pendulum
        pend_x = CART_X_MIDDLE -PENDULUM_LENGTH_TO_CM * np.sin(theta)
        pend_y = CART_Y_TOP - PENDULUM_LENGTH_TO_CM * np.cos(theta)
        canvas.create_line(
            CART_X_MIDDLE, CART_Y_TOP,
            pend_x, pend_y,
            fill="black", width=5
        )
        canvas.create_oval(
            pend_x-5, pend_y-5,
            pend_x+5, pend_y+5,
            fill=COLOR_PENDULUM.hex, outline="black"
        )

        # Draw ruler
        VISIBLE_RANGE = WIDTH / PIXEL_PER_METER
        TICK_SPACING = 0.1 # in meters
        min_x = x - VISIBLE_RANGE / 2
        first_tick = np.floor(min_x / TICK_SPACING + 1) * TICK_SPACING

        # Tick spacing in meters
        for t in range(int(VISIBLE_RANGE / TICK_SPACING)):
            tick_x = first_tick + t * TICK_SPACING
            tick_screen_x = CART_X_MIDDLE + (tick_x - x) * PIXEL_PER_METER
            canvas.create_line(tick_screen_x, GROUND_Y - 5,
                               tick_screen_x, GROUND_Y + 5)
            canvas.create_text(tick_screen_x, GROUND_Y + 15,
                               text=f"{tick_x:.1f}", font=("Arial", 8))

        # Draw control input (arrow pushing the cart)
        if control_input is not None and float(control_input) != 0:
            force = float(control_input)
            arrow_x = CART_X_LEFT if force < 0 else CART_X_RIGHT
            arrow_y = CART_Y_MIDDLE
            arrow_dx = np.clip(force, -5, 5) * 50
            color = COLOR_FORCE.hex
            if abs(force) > 5:
                color = COLOR_FORCE.complementary_color().hex
            canvas.create_line(
                arrow_x, arrow_y, arrow_x + arrow_dx, arrow_y,
                fill=color, width=3, arrow=tk.LAST
            )

    def energy(self) -> float:
        x, x_dot, theta, theta_dot = tuple(self.state)

        x_p_dot = x_dot - self.l * np.cos(theta) * theta_dot
        y_p_dot = -self.l * np.sin(theta) * theta_dot
        x_dot_norm = np.sqrt(x_p_dot**2 + y_p_dot**2)

        potential_energy = self.m_p * self.g * self.l * np.cos(theta)

        cinematic_energy = 0.5 * self.I * (theta_dot**2) + \
                           0.5 * self.m_p * (x_dot_norm**2) + \
                           0.5 * self.m_c * (x_dot**2)

        return cinematic_energy + potential_energy

    def plot_theta_episodes_traces(
            self,
            episodes: Episodes,
            color: Color = COLOR_PENDULUM,
        ) -> list[go.Scatter]:

        # Time ticks
        T = episodes.T
        time_including_T = np.arange(T+1) * self.dt # (T+1,)

        _, balancing_mask, _ = self.compute_balancing_metrics(episodes)

        # Pendulum angle traces
        theta = episodes.states[:, :, 2].copy()
        theta[~balancing_mask] = np.nan
        theta_traces = [
            go.Scatter(
                x=time_including_T,
                y=np.rad2deg(theta[i]),
                mode="lines",
                line=dict(color=color.hex, width=1),
                opacity=0.5,
                hoverinfo="skip",
            ) for i in range(len(episodes))
        ]
        theta_traces.extend(
            [
                go.Scatter(
                    x=[0, (episodes.T + 1) * self.dt],
                    y=[threshold, threshold],
                    mode="lines",
                    line=dict(color=color.hex, width=0.5, dash="dash"),
                    name=f"{threshold}° balance threshold",
                )
                for threshold in [-90, 90]
            ]
        )
        return theta_traces
