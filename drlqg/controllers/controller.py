# Typing
from typing import Generic, TypeVar

# Python
from abc import abstractmethod, ABC

# NumPy
import numpy as np

# DR-LQG
from drlqg import Timestep, TimeHorizon, InfiniteTimeHorizon
from drlqg.utils import finite_horizon_only, validate_time_horizon

Observation = TypeVar("Observation")
ControlInput = TypeVar("ControlInput")

class Controller(ABC, Generic[ControlInput, Observation]):
    """
    Abstract class for controllers.

    Control Law:
        Given an observation y_t, the control input u_t determined by the
        controller can be computed by calling the controller instance via
            u_t = controller(y_t).
        In particular, the controller has access to the full history of
        observations y_0, ..., y_t and may store any internal state it needs to
        compute the control inputs.

    Properties:
        timestep: `Timestep` the current timestep of the controller.
        time_horizon: `TimeHorizon` the time horizon of the controller.
        T: `int` finite time horion of the controller, if finite horizon.
        is_finite_horizon: `bool` whether or not the controller is finite
                           horizon.
        is_infinite_horizon: `bool` whether or not the controller is infinite
                             horizon.
        time_horizon_reached: `bool` whether or not the controller has reached
                              its time horizon.
    """

    # Constructor
    def __init__(
            self,
            time_horizon: TimeHorizon = InfiniteTimeHorizon
        ):
        """
        Construct an abstract generic controller.

        Optional Args:
            time_horizon: `(int)` or `np.inf` time horizon of the system.
                          Default is infinite horizon, i.e., `np.inf`.
        """
        self.__timestep = 0
        self.__time_horizon = validate_time_horizon(time_horizon)

    # Reset
    def reset(self) -> None:
        """ Reset the controller to its initial state. """
        self.__timestep = 0

    # Control input
    def control_input(self, observation: Observation) -> ControlInput:
        """
        Given an observation, compute the control input.
        """
        if self.time_horizon_reached:
            raise Exception(
                f"Controller has reached its time horizon T={self.T}."
            )
        u = self._control_input(observation)
        self.__timestep += 1
        return u

    def __call__(self, observation: Observation) -> ControlInput:
        return self.control_input(observation)

    @abstractmethod
    def _control_input(self, observation: Observation) -> ControlInput:
        """
        Internal abstract method to compute the control input given an
        observation.
        """
        pass

    # Properties
    @property
    def timestep(self) -> Timestep:
        """ `Timestep`: The current timestep of the controller (`int`). """
        return self.__timestep

    @property
    def time_horizon(self) -> TimeHorizon:
        """
        `TimeHorizon`: The time horizon of the controller (`int` or `np.inf`).

        Note:
            Unlike `T`, this property can return `np.inf` if the controller is
            infinite horizon.
        """
        return self.__time_horizon

    @property
    def is_infinite_horizon(self) -> bool:
        """
        `bool`: Whether or not the controller is infinite horizon.
        """
        return np.isinf(self.time_horizon)

    @property
    def time_horizon_reached(self) -> bool:
        """
        `bool`: Whether or not the time horizon of the controller has been
        reached.
        """
        return self.timestep >= self.time_horizon

    @property
    @finite_horizon_only
    def T(self) -> int:
        """
        `int`: The finite time horizon of the controller.

        Raises:
            ValueError: If the controller is infinite horizon.
        """
        # Error is raised via the `for_finite_horizon_only` decorator
        return int(self.time_horizon)

    def latex(self, decimals: int = 2, max_dim: int = 3) -> str:
        """ `str`: The LaTeX representation of the controller. """
        return r"$\text{" + f"{self.__class__.__name__}(?)" + r"}$"
