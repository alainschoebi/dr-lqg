# Typing
from typing import Generic, Literal, Optional, TypeVar, cast, overload

# NumPy
import numpy as np

# Python
from tqdm import tqdm

# DR-LQG
from drlqg import Timestep, TimeHorizon
from drlqg.systems import System
from drlqg.controllers import Controller
from drlqg.distributions import Distribution
from drlqg.simulation.episode import Episode
from drlqg.simulation.episodes import Episodes
from drlqg.utils import validate_time_horizon

# Utils
from alutils import Number, get_logger
logger = get_logger(__name__)

State = TypeVar("State", float, np.ndarray)
ControlInput = TypeVar("ControlInput")
Observation = TypeVar("Observation")
Disturbance = TypeVar("Disturbance")


class Simulation(Generic[State, ControlInput, Observation, Disturbance]):
    """
    Simulate a system controlled by a controller.

    Properties:
        system: `System` system being simulated.
        controller: `Controller` controller applied to the system.
        init_state: Initial state or initial-state distribution.
        simulation_time_horizon: `TimeHorizon` simulation time horizon.
        timestep: `Timestep` current simulation timestep.
        time_horizon_reached: `bool` whether the simulation horizon is reached.
    """

    def __init__(
            self,
            system: System[State, ControlInput, Observation, Disturbance],
            controller: Controller[ControlInput, Observation],
            init_state: State | Distribution[State] | Distribution[float],
            time_horizon: Optional[TimeHorizon] = None,
            *,
            no_reset: bool = False,
        ):
        """
        Construct a simulation.

        Args:
            system: `System` system to simulate.
            controller: `Controller` controller applied to the system.
            init_state: Initial state or `Distribution` of the initial state.

        Optional Args:
            time_horizon: `TimeHorizon` simulation time horizon. If `None`, the
                          the smallest time horizon between the system and
                          controller are used.
            no_reset: `bool` whether to preserve the current system and
                      controller state. Default is False.

        Raises:
            ValueError: if `time_horizon` is invalid or exceeds the system or
                        controller horizon.
        """
        self.system = system
        self.controller = controller

        # Initial state casting
        self.init_state = init_state
        if (
            isinstance(init_state, Distribution)
            and init_state.scalar
            and system.state_type == np.ndarray
        ):
            self.init_state = init_state.to_ndarray_distribution()

        # Simulation time horizon
        if time_horizon is None:
            time_horizon = min(
                self.system.time_horizon, self.controller.time_horizon
            )
        self.set_simulation_time_horizon(time_horizon)

        # Reset simulation (unless `no_reset` is `True`)
        if not no_reset:
            self.reset()

    def reset(self) -> None:
        """ Reset the system and controller to timestep zero. """
        if isinstance(self.init_state, Distribution):
            init_state = cast(State, self.init_state.sample())
        else:
            init_state = cast(State, self.init_state)

        self.system.reset(init_state)
        self.controller.reset()

    def __iter__(self):
        yield self.system
        yield self.controller
        yield self.init_state

    def set_simulation_time_horizon(self, time_horizon: TimeHorizon) -> None:
        """
        Set the simulation time horizon.

        Args:
            time_horizon: `TimeHorizon` new simulation time horizon.

        Raises:
            ValueError: if `time_horizon` is invalid or exceeds the system or
                        controller horizon.
        """
        validate_time_horizon(time_horizon)
        if time_horizon > self.system.time_horizon:
            logger.error(
                f"Simulation time horizon `{time_horizon}` is greater "
                f"than the system's time horizon "
                f"`{self.system.time_horizon}`. Please set a "
                f"smaller time horizon."
            )
            raise ValueError(
                f"Simulation time horizon `{time_horizon}` is greater "
                f"than the system's time horizon "
                f"`{self.system.time_horizon}`. Please set a "
                f"smaller time horizon."
            )
        if time_horizon > self.controller.time_horizon:
            logger.error(
                f"Simulation time horizon `{time_horizon}` is greater "
                f"than the controller's time horizon "
                f"`{self.controller.time_horizon}`. Please set a "
                f"smaller time horizon."
            )
            raise ValueError(
                f"Simulation time horizon `{time_horizon}` is greater "
                f"than the controller's time horizon "
                f"`{self.controller.time_horizon}`. Please set a "
                f"smaller time horizon."
            )
        self.__simulation_time_horizon = time_horizon

    @property
    def simulation_time_horizon(self) -> TimeHorizon:
        """ `TimeHorizon`: Simulation time horizon. """
        return self.__simulation_time_horizon

    @property
    def time_horizon_reached(self) -> bool:
        """ `bool`: Whether the simulation time horizon has been reached. """
        return self.timestep >= self.simulation_time_horizon

    @overload
    def step(
            self,
            return_y_u_v_g_g: Literal[False] = False,
        ) -> ControlInput: ...

    @overload
    def step(
            self,
            return_y_u_v_g_g: Literal[True],
        ) -> tuple[
            Observation, ControlInput, Disturbance, float, float | None
        ]: ...

    def step(
            self,
            return_y_u_v_g_g: bool = False,
        ) -> ControlInput | tuple[
            Observation, ControlInput, Disturbance, float, float | None
        ]:
        """
        Perform one step of the simulation.

        Optional Args:
            return_y_u_v_g_g: `bool` whether to return the observation,
                              control input, disturbance, stage cost, and
                              terminal cost. Default is False.

        Returns:
            control_input: Control input applied at the current timestep.

        Optional Returns:
            step_results: Tuple `(y_t, u_t, v_t, g_t, g_T)`, returned when
                          `return_y_u_v_g_g` is True.

        Raises:
            Exception: if the system and controller are not synchronized or
                       the simulation time horizon has been reached.
        """
        # Ensure that the system and controller are synchronized
        if not self.system.timestep == self.controller.timestep:
            logger.error(
                f"System `{self.system.__class__.__name__}` and controller "
                f"`{self.controller.__class__.__name__}` are not synchronized."
            )
            raise Exception(
                f"System `{self.system.__class__.__name__}` and controller "
                f"`{self.controller.__class__}` are not synchronized."
            )

        # Ensure that the simulation time horizon of is not reached
        if self.time_horizon_reached:
            logger.error(
                "Maximum number of simulation timesteps "
                f"`{self.simulation_time_horizon}` was reached. Can't "
                f"simulate further."
            )
            raise Exception(
                "Maximum number of simulation timesteps "
                f"`{self.simulation_time_horizon}` was reached. Can't "
                f"simulate further."
            )

        # Observe the system
        y_t = self.system.observe()

        # Get control input from controller given past observations
        u_t = self.controller(y_t)

        # Forward system
        v_t, g_t = self.system.forward(u_t)

        # Check if the system's time horizon is reached, and if so, add the
        # terminal cost
        g_T = None
        if self.system.time_horizon_reached:
            g_T = self.system.add_terminal_cost()

            logger.debug(
                "System has reached its time horizon. Terminal cost was added."
            )

        return u_t if not return_y_u_v_g_g else (y_t, u_t, v_t, g_t, g_T)

    def _check_and_reset_before_run(self) -> None:
        if np.isinf(self.simulation_time_horizon):
            logger.error(
                "Cannot run a full simulation for an infinite time number of "
                "timesteps, i.e., `simulation_time_horizon=np.inf`. "
                "Please set `simulation_time_horizon` to a finite number. "
                "Alternatively, set `simulation_time_horizon` to `None` "
                "and provide a finite horizon system or controller."
            )
            raise ValueError(
                "Cannot run a full simulation for an infinite time number of "
                "timesteps, i.e., `simulation_time_horizon=np.inf`. "
                "Please set `simulation_time_horizon` to a finite number. "
                "Alternatively, set `simulation_time_horizon` to `None` "
                "and provide a finite horizon system or controller."
            )

        # Reset the simulation if it is not starting from timestep 0
        if not self.timestep == 0:
            logger.warning(
                "The simulation was not at timestep 0. Automatically "
                "resetting the simulation before running it."
            )
            self.reset()

        return

    def run(self) -> float:
        """
        Run the simulation once from timestep zero until the simulation time
        horizon is reached. Return the accumulated cost.

        Returns:
            accumulated_cost: `float` final accumulated cost.

        Note:
            The simulation is automatically reset before running if it is not
            already at timestep zero.
        """
        # Verify that the time horizon is finite and reset the simulation
        self._check_and_reset_before_run()

        # Run the simulation
        while self.timestep < self.simulation_time_horizon:
            self.step()

        return self.system.accumulated_cost

    def run_episode(self) -> Episode:
        """
        Run the simulation once from timestep zero until the simulation time
        horizon is reached. Return the episode results.

        Returns:
            episode: `Episode` simulation results.

        Note:
            The simulation is automatically reset before running if it is not
            already at timestep zero.
        """
        # Verify that the time horizon is finite and reset the simulation
        self._check_and_reset_before_run()

        # lists
        x: list[State] = []                 # T+1 states
        y: list[Observation] = []           # T observations
        u: list[ControlInput] = []          # T control inputs
        v: list[Disturbance] = []           # T disturbances
        g: list[float] = []                 # T stage costs
        g_T: float | None = None            # terminal cost (if applicable)
        accumulated_costs: list[float] = [] # T+1 accumulated costs

        # Run simulation
        while self.timestep < self.simulation_time_horizon:

            x_t = self.system.state
            accumulated_cost_t = self.system.accumulated_cost
                                  # Note: equals \sum_{0:t-1} g_t(x_t, u_t, w_t)

            y_t, u_t, v_t, g_t, g_T = self.step(return_y_u_v_g_g=True)

            x.append(x_t); y.append(y_t); u.append(u_t); v.append(v_t)
            g.append(g_t); accumulated_costs.append(accumulated_cost_t)

        # Final timestep
        x_T = self.system.state
        accumulated_cost_T = self.system.accumulated_cost
        x.append(x_T)
        accumulated_costs.append(accumulated_cost_T)

        if isinstance(u[0], Number):
            u = list(np.array(u)[:, None])
        if (
            not isinstance(x[0], np.ndarray)
            or not isinstance(y[0], np.ndarray)
            or not isinstance(u[0], np.ndarray)
            or not isinstance(v[0], np.ndarray)
        ):
            raise TypeError(
                "States, observations, control inputs and disturbances "
                "must be of type `np.ndarray`. This is required for "
                "constructing an `Episode`."
            )
        return Episode(
            cast(list[np.ndarray], x), cast(list[np.ndarray], y),
            cast(list[np.ndarray], u), cast(list[np.ndarray], v),
            stage_costs=g, terminal_cost=g_T,
            accumulated_costs=accumulated_costs
        )

    def run_n_episodes(self, n_episodes: int) -> Episodes:
        """
        Run the simulation for `n_episodes` episodes and return the episodes.

        Args:
            n_episodes: `int` number of episodes to simulate.

        Returns:
            episodes: `Episodes` simulation results.
        """
        if not isinstance(n_episodes, int) or not n_episodes > 0:
            raise ValueError("Number of episodes must a positive integer.")

        # Check if simulation timestep if 0
        if not self.system.timestep == 0 or not self.controller.timestep == 0:
            logger.warning(
                "The current timesteps of the system or controller are not "
                "0. Both the system and the controller will automatically be "
                "reset before running the simulation."
            )

        # Run the simulation `n_episodes` times and store the episodes
        episodes, _total_costs = [], []
        with tqdm(total=n_episodes, desc="Simulating episodes",
                  unit="episode") as pbar:
            for _ in range(n_episodes):
                self.reset()
                episode = self.run_episode()
                episodes.append(episode)

                # Progress bar
                _total_costs.append(episode.total_cost)
                pbar.set_postfix(avg_cost=f"{np.mean(_total_costs):.2f}")
                pbar.update(1)

        return Episodes(episodes)

    @property
    def timestep(self) -> int:
        """ `int`: Current simulation timestep. """
        # Ensure that the system and controller are synchronized
        if not self.system.timestep == self.controller.timestep:
            raise ValueError("System and controller are not synchronized.")
        return self.system.timestep

    def analytical_expected_cost(self) -> float:
        """
        Compute the expected cost of the simulation if available.

        Returns:
            expected_cost: `float` expected cost of the simulation.
        """

        try:
            J = self.controller.analytical_expected_cost( # type: ignore
                self.system, self.init_state
            )
        except Exception as e:
            raise Exception(
                f"Cannot compute analytical expected cost. Error: {e}."
            )
        return J
