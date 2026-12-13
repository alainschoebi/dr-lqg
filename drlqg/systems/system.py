# Typing
from typing import Generic, TypeVar, Optional, cast

# Python
from abc import abstractmethod, ABC

# NumPy
import numpy as np

# DR-LQG
from drlqg.definitions.structures import Timestep, TimeHorizon
from drlqg.utils import finite_horizon_only, validate_time_horizon

# Utils
from alutils import Number

State = TypeVar("State")
ControlInput = TypeVar("ControlInput")
Observation = TypeVar("Observation")
Disturbance = TypeVar("Disturbance")

class System(ABC, Generic[State, ControlInput, Observation, Disturbance]):
    """
    Abstract class for dynamical systems.

    Time Horizon:
        A positive integer (`int`) for finite-horizon systems or `np.inf` for
        infinite-horizon systems.

    State Dynamics:
        The state x_t evolves according to the dynamics
            x_{t+1} = f_t(x_t, u_t, v_t)
        where u_t is the control input and v_t is a disturbance whose
        distribution is fully determined by x_t, u_t, and t.

    Observation Model:
        The observation y_t is generated according to the observation model
            y_t = h_t(x_t, w_t)
        where w_t is a disturbance whose distribution is fully determined by
        x_t and t.

    Costs:
        The stage cost is incurred at each timestep t and given by
            g_t(x_t, u_t, v_t).
        The terminal cost is incurred at the final timestep T and given by
            g_T(x_T).
        The total cost is the sum of the stage costs and the terminal cost:
            sum_{t=0}^{T-1} g_t + g_T.

    Properties:
        state: `State` the current state of the system.
        timestep: `Timestep` the current timestep of the system.
        time_horizon: `TimeHorizon` the time horizon of the system.
        T: `int` finite time horion of the system, if finite horizon.
        state_type: `type` the type of the state of the system.
        accumulated_cost: `float` the accumulated cost of the system so far.
        is_finite_horizon: `bool` whether or not the system is finite horizon.
        is_infinite_horizon: `bool` whether or not the system is infinite
                             horizon.
        time_horizon_reached: `bool` whether or not the system has reached its
                              time horizon.
    """

    # Constructor
    def __init__(
            self,
            time_horizon: TimeHorizon = np.inf,
        ):
        """
        Constructor for the `System` class.

        Optional Args:
            time_horizon: `int` or `np.inf` time horizon of the system.
                          Default is infinite horizon, i.e., `np.inf`.
        """

        self.__timestep = 0
        self.__time_horizon = validate_time_horizon(time_horizon)
        self.set_state(None)
        self.__accumulated_cost = 0
        self.__already_observed = False

   # Reset
    def reset(self, initial_state: Optional[State] = None) -> None:
        """
        Reset the system and set the state to a given initial state.

        Optional Args:
            initial_state: `State` the initial state to set the system to.
        """
        self.__timestep = 0
        self.set_state(initial_state)
        self.__accumulated_cost = 0
        self.__already_observed = False

    # Forward
    def forward(self, control_input: ControlInput) -> tuple[Disturbance, float]:
        """
        Forward the system one timestep given a control input.

        Args:
            control_input: `ControlInput` the control input to apply to the system
                           at the current timestep.

        Returns:
            disturbance: `Disturbance` the disturbance at the current timestep.
            stage_cost:  `float` the stage cost incurred by the system at the
                       current timestep.
        """
        if self.time_horizon_reached:
            raise Exception(
                f"System has reached its time horizon T={self.time_horizon}."
            )
        disturbance = self._disturbance(control_input) # v_t
        stage_cost = self._stage_cost(control_input, disturbance) # g_t
        self.state = self._dynamics(control_input, disturbance) # x_{t+1}
        self.__accumulated_cost += stage_cost

        self.__already_observed = False
        self.__timestep += 1 # t -> t+1

        return disturbance, stage_cost

    @abstractmethod
    def _dynamics(
            self,
            control_input: ControlInput,
            disturbance: Disturbance
        ) -> State:
        """
        A deterministic function returning the next state given the current
        timestep t, the current state x_t, the control input u_t, and a process
        disturbance realization v_t.
        """
        pass

    def _disturbance(self, control_input: ControlInput) -> Disturbance:
        """
        `Disturbance`: a function returning the process disturbance realization
        at the current timestep given the current state and control input.
        """
        return cast(Disturbance, None)

    def add_terminal_cost(self) -> float:
        if not self.time_horizon_reached:
            raise Exception(
                f"Terminal cost cannot be added since the system at timestep " +
                f"t={self.timestep} has not yet reached its time horizon " +
                f"T={self.time_horizon}."
            )
        terminal_cost = self._terminal_cost()
        self.__accumulated_cost += terminal_cost
        return terminal_cost

    # Cost
    def _stage_cost(
            self,
            control_input: ControlInput,
            disturbance: Disturbance
        ) -> float:
        return 0

    def _terminal_cost(self) -> float:
        return 0

    # Observation
    def observe(
            self, bypass_onetime_observation: bool = False
        ) -> Observation:
        if bypass_onetime_observation: return self._observe()
        if self.__already_observed:
            raise Exception("System has already been observed.")
        self.__already_observed = True
        return self._observe()

    def _observe(self) -> Observation:
        return cast(Observation, self.state)


    # Properties and setters
    @property
    @abstractmethod
    def state_type(self) -> type:
        """ `type`: Type of the state of the system. """
        pass

    @property
    def timestep(self) -> int:
        """ `int`: The current timestep of the system. """
        return self.__timestep

    @property
    def time_horizon(self) -> TimeHorizon:
        """
        `TimeHorizon`: Time horizon of the system, either a positive integer
        `int` or `np.inf`.

        Note:
            Unlike `T`, this property can return `np.inf` if the system is
            infinite horizon.
        """
        return self.__time_horizon

    @property
    @finite_horizon_only
    def T(self) -> int:
        """
        `Timestep`: The finite time horizon of the system (`int`).

        Note: if the system is infinite horizon, the property will raise
              `ValueError` since the time horizon `T` is infinite.
        """
        # Error is raised via the `for_finite_horizon_only` decorator
        return int(self.time_horizon)

    @property
    def is_infinite_horizon(self) -> bool:
        """ `bool`: Whether or not the time horizon is infinite. """
        return np.isinf(self.time_horizon)

    @property
    def is_finite_horizon(self) -> bool:
        """ `bool`: Whether or not the time horizon is finite. """
        return not self.is_infinite_horizon

    @property
    def time_horizon_reached(self) -> bool:
        """ `bool`: Whether or not the time horizon has been reached. """
        return self.timestep >= self.time_horizon

    @property
    def accumulated_cost(self) -> float:
        """ `float`: The accumulated cost of the system so far. """
        return self.__accumulated_cost

    def set_state(self, state: Optional[State]) -> None:
        self.__state: State | None
        if state is None:
            self.__state = None
        elif isinstance(state, np.ndarray):
            self.__state = state.copy()
            self.__state.flags.writeable = False # Make read-only
        elif isinstance(state, Number):
            self.__state = state
        else:
            raise NotImplementedError(
                f"State with type `{type(state)}` is not supported."
            )

    @property
    def state(self) -> State:
        """
        `State`: The current state of the system.

        Raises
            ValueError: if the state is not set, i.e., if the state is `None`.
        """
        if self.__state is None:
            raise ValueError(
                "State is not set. Cannot access the state of the system."
            )
        return self.__state

    @state.setter
    def state(self, state: Optional[State]) -> None:
        """ Set the state of the system. """
        self.set_state(state)

    # Representation
    def __repr__(self):
        return self.__str__()

    def __str__(self):
        return f"{self.__class__.__name__} at timestep {self.timestep} " + \
               f"with:\n" + \
               f"  - time horizon: {self.time_horizon}\n" + \
               f"  - accumulated cost: {self.accumulated_cost:.4g}\n" + \
               f"  - state: {self.__state}\n"
