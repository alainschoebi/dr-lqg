from __future__ import annotations

# Typing
from typing import Optional

# NumPy
import numpy as np
from numpy.typing import NDArray

# Python
from pathlib import Path

# DR-LQG
from drlqg import Timestep

# Utils
from alutils import Number, get_logger
logger = get_logger(__name__)


class Episode:
    """
    Results of a single simulation episode.

    Properties:
        states: `NDArray(T+1, ...)` state trajectory.
        observations: `NDArray(T, ...)` observation trajectory.
        control_inputs: `NDArray(T, ...)` control input trajectory.
        disturbances: `NDArray(T, ...)` disturbance trajectory.
        stage_costs: `NDArray(T,)` stage costs.
        accumulated_costs: `NDArray(T+1,)` accumulated costs.
        terminal_cost: `float` or `None` terminal cost.
        total_cost: `float` total episode cost.

    Note:
        States, observations, control inputs, and disturbances must be NumPy
        arrays or scalars.
    """

    # Constructor
    def __init__(
            self,
            states: list[NDArray],
            observations: list[NDArray],
            control_inputs: list[NDArray],
            disturbances: list[NDArray],
            *,
            stage_costs: Optional[list[float]] = None,
            terminal_cost: float | None = None,
            accumulated_costs: Optional[list[float]] = None,
        ):
        """
        Construct an episode from simulation trajectories and costs.

        Args:
            states: `list[NDArray]` state trajectory of length `T+1`.
            observations: `list[NDArray]` observation trajectory of length `T`.
            control_inputs: `list[NDArray]` control input trajectory of length
                            `T`.
            disturbances: `list[NDArray]` disturbance trajectory of length `T`.

        Optional Args:
            stage_costs: `list[float]` stage costs of length `T`.
            terminal_cost: `float` terminal cost, or `None` if the system time
                           horizon was not reached.
            accumulated_costs: `list[float]` accumulated costs of length `T+1`.
        """

        T = len(control_inputs)
        if (
            not len(states) == T + 1
            or not len(observations) == T
            or not len(control_inputs) == T
            or not len(disturbances) == T
            or stage_costs is not None and not len(stage_costs) == T
            or accumulated_costs is not None
            and not len(accumulated_costs) == T + 1
        ):
            raise ValueError(
                "The lengths of states, observations, control inputs, "
                "disturbances, stage costs, and accumulated costs must be "
                "consistent with each other."
            )

        if not len(states) > 0:
            raise ValueError("Can't initialize an empty simulation run.")

        if (
            not isinstance(states[0], (np.ndarray, Number))
            or not isinstance(observations[0], (np.ndarray, Number))
            or not isinstance(control_inputs[0], (np.ndarray, Number))
            or not isinstance(disturbances[0], (np.ndarray, Number))
        ):
            raise NotImplementedError(
                "Only NumPy arrays and scalars are supported."
            )

        # Costs and consistency checks
        # If both stage costs and accumulated costs are provided, check that
        # they are consistent with each other (and with the terminal cost).
        consistent = True
        if stage_costs is None and accumulated_costs is None:
            raise ValueError(
                "Either `stage_costs` or `accumulated_costs` must be provided."
            )

        computed_stage_costs, computed_accumulated_costs = None, None
        if accumulated_costs is not None:
            self.__accumulated_costs = np.array(accumulated_costs) # (T+1,)
            computed_stage_costs = Episode.accumulated_costs_to_stage_costs(
                self.accumulated_costs, terminal_cost
            )
            if stage_costs is not None:
                consistent &= np.allclose(
                    computed_stage_costs, stage_costs, rtol=1e-4,
                )
            else:
                self.__stage_costs = computed_stage_costs

        if stage_costs is not None:
            self.__stage_costs = np.array(stage_costs) # (T,)
            computed_accumulated_costs = \
                Episode.stage_costs_to_accumulated_costs(
                    self.stage_costs, terminal_cost
                )
            if accumulated_costs is not None:
                consistent &= np.allclose(
                    computed_accumulated_costs, accumulated_costs, rtol=1e-4,
                )
            else:
                self.__accumulated_costs = computed_accumulated_costs

        if not consistent:
            def _max(arr: list[float] | NDArray | None) -> str | float:
                return np.max(arr) if arr is not None else "--"

            logger.error(
                "The provided stage costs, accumulated costs, and terminal "
                "cost are not consistent with each other. \n"
                f"  - Stage costs max: {_max(stage_costs)}"
                f"  - Computed stage costs max: {_max(computed_stage_costs)}"
                f"  - Accumulated costs max: {_max(accumulated_costs)}\n"
                f"  - Computed accumulated costs max: "
                f"{_max(computed_accumulated_costs)}"
            )
            raise ValueError(
                "The provided stage costs, accumulated costs, and terminal "
                "cost are not consistent with each other."
            )

        # Save attributes
        self.__states: NDArray = np.array(states) # (T+1, ...)
        self.__observations: NDArray = np.array(observations) # (T, ...)
        self.__control_inputs: NDArray = np.array(control_inputs) # (T, ...)
        self.__disturbances: NDArray = np.array(disturbances) # (T, ...)
        self.__terminal_cost: float | None = terminal_cost # scalar

        # Make read-only
        self.__states.flags.writeable = False
        self.__observations.flags.writeable = False
        self.__control_inputs.flags.writeable = False
        self.__disturbances.flags.writeable = False
        self.__stage_costs.flags.writeable = False
        self.__accumulated_costs.flags.writeable = False

    # Costs conversion
    @classmethod
    def stage_costs_to_accumulated_costs(
            cls, stage_costs: NDArray, terminal_cost: float | None
        ) -> NDArray:
        """
        Convert stage costs to accumulated costs.

        Args:
            stage_costs: `NDArray(T,)` stage costs.
            terminal_cost: `float` or `None` terminal cost.

        Returns:
            accumulated_costs: `NDArray(T+1,)` accumulated costs.
        """
        accumulated_costs = np.cumsum([0] + list(stage_costs))
        if terminal_cost is not None:
            accumulated_costs[-1] += terminal_cost
        return accumulated_costs

    @classmethod
    def accumulated_costs_to_stage_costs(
            cls, accumulated_costs: NDArray, terminal_cost: float | None
        ) -> NDArray:
        """
        Convert accumulated costs to stage costs.

        Args:
            accumulated_costs: `NDArray(T+1,)` accumulated costs.
            terminal_cost: `float` or `None` terminal cost.

        Returns:
            stage_costs: `NDArray(T,)` stage costs.
        """
        stage_costs = np.diff(accumulated_costs)
        if terminal_cost is not None:
            stage_costs[-1] -= terminal_cost
        return stage_costs

    # Properties
    @property
    def T(self) -> Timestep:
        """ `int`: Number of timesteps in the episode. """
        return len(self.control_inputs)

    @property
    def states(self) -> NDArray:
        """ `NDArray(T+1, ...)`: State trajectory. """
        return self.__states

    @property
    def observations(self) -> NDArray:
        """ `NDArray(T, ...)`: Observation trajectory. """
        return self.__observations

    @property
    def control_inputs(self) -> NDArray:
        """ `NDArray(T, ...)`: Control input trajectory. """
        return self.__control_inputs

    @property
    def disturbances(self) -> NDArray:
        """ `NDArray(T, ...)`: Disturbance trajectory. """
        return self.__disturbances

    @property
    def stage_costs(self) -> NDArray:
        """ `NDArray(T,)`: Stage costs. """
        return self.__stage_costs

    @property
    def accumulated_costs(self) -> NDArray:
        """ `NDArray(T+1,)`: Accumulated costs. """
        return self.__accumulated_costs

    @property
    def terminal_cost(self) -> float | None:
        """
        `float` or `None`: Terminal cost of the episode.

        Note:
            The terminal cost is `None` if the system did not reach its time
            horizon during the episode.
        """
        return self.__terminal_cost

    @property
    def time_horizon_reached(self) -> bool:
        """ `bool`: Whether the system reached its time horizon. """
        return self.terminal_cost is not None

    @property
    def total_cost(self) -> float:
        """ `float`: Total episode cost. """
        return self.accumulated_costs[-1]

    # Methods
    def __len__(self) -> Timestep:
        return self.T

    def __getitem__(self, t: Timestep) -> tuple[NDArray, NDArray, float]:
        """ Return `(x_t, u_t, g_t)` at timestep `t`. """
        return self.states[t], self.control_inputs[t], self.stage_costs[t]

    def __iter__(self):
        for idx in range(len(self)):
            yield self[idx]

    # Representation
    def __str__(self) -> str:
        return f"Episode(T={self.T}, total_cost={self.total_cost:.2f})"

    def __repr__(self) -> str:
        return self.__str__()

    # Import and export
    @staticmethod
    def from_npz(
            filename: str | Path,
        ) -> Episode:
        """
        Import the episode trajectories from a `.npz` file.

        Args:
            filename: `str` or `Path` source `.npz` file.

        Returns:
            episode: `Episode` loaded from the file.
        """
        filename = Path(filename)
        if not filename.suffix == ".npz":
            raise ValueError("The input file must have a `.npz` extension.")
        if not filename.exists():
            raise FileNotFoundError(
                f"The input file `{filename}` does not exist."
            )
        data = np.load(filename, allow_pickle=True)
        if "terminal_costs" in data:
            raise ValueError(
                "The input file must contain the key `terminal_cost`, not "
                "`terminal_costs`, which is used for multiple episodes. "
                "Consider using `Episodes.from_npz()` instead if loading "
                "`Episodes`."
            )

        keys = ["states", "observations", "control_inputs", "disturbances",
                "stage_costs", "accumulated_costs", "terminal_cost"]
        if not all(key in data for key in keys):
            raise ValueError(
                f"The input file must contain the keys {keys}."
            )

        # Extract the data
        x = data["states"]
        y = data["observations"]
        u = data["control_inputs"]
        v = data["disturbances"]
        g = data["stage_costs"]
        a = data["accumulated_costs"]
        g_T = data["terminal_cost"].item() # None | float

        if (
            not all(
                isinstance(arr, np.ndarray) for arr in [x, y, u, v, g, a]
            )
            or not (g_T is None or isinstance(g_T, Number))
        ):
            raise ValueError(
                "The states, observations, control inputs, disturbances, "
                "stage costs, and accumulated costs must be NumPy arrays, "
                "and the terminal cost must be a float."
            )

        return Episode(
            states=data["states"],
            observations=data["observations"],
            control_inputs=data["control_inputs"],
            disturbances=data["disturbances"],
            stage_costs=data["stage_costs"],
            accumulated_costs=data["accumulated_costs"],
            terminal_cost=data["terminal_cost"].item() # float or None
        )

    def export_npz(
            self,
            filename: str | Path,
        ) -> None:
        """
        Export the episode as a `.npz` file. The file will contain the states,
        observations, control inputs, disturbances, stage costs and accumulated
        costs.

        Args:
            filename: `str` or `Path` destination `.npz` file.
        """
        filename = Path(filename)
        if not filename.suffix == ".npz":
            raise ValueError("The output file must have a `.npz` extension.")

        # Save the disturbances to the file
        np.savez(
            filename,
            states=self.states,
            observations=self.observations,
            control_inputs=self.control_inputs,
            disturbances=self.disturbances,
            stage_costs=self.stage_costs,
            accumulated_costs=self.accumulated_costs,
            terminal_cost=np.array(self.terminal_cost, dtype=object)
        )
