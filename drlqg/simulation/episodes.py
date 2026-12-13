from __future__ import annotations

# NumPy
import numpy as np
from numpy.typing import NDArray
from numpy.ma import MaskedArray

# Python
from pathlib import Path

# DR-LQG
from drlqg import Timestep
from drlqg.simulation.episode import Episode

# Utils
from alutils import get_logger
logger = get_logger(__name__)


class Episodes:
    """
    Results of `N` simulation episodes with a common time horizon `T`.

    Properties:
        episodes: `list[Episode]` individual episodes.
        states: `NDArray(N, T+1, ...)` state trajectories.
        observations: `NDArray(N, T, ...)` observation trajectories.
        control_inputs: `NDArray(N, T, ...)` control input trajectories.
        disturbances: `NDArray(N, T, ...)` disturbance trajectories.
        stage_costs: `NDArray(N, T)` stage costs.
        accumulated_costs: `NDArray(N, T+1)` accumulated costs.
        terminal_costs: `MaskedArray(N,)` terminal costs.
        total_costs: `NDArray(N,)` total episode costs.
    """

    # Constructor
    def __init__(
            self,
            episodes: list[Episode],
        ):
        """
        Construct a collection from episodes with common time horizon.

        Args:
            episodes: `list[Episode]` non-empty list of episodes.
        """

        if not len(episodes) > 0:
            raise ValueError(
                "Can't initialize an Episodes instance from an empty list of "
                "episodes."
            )

        # Check that all episodes have the same length
        T = episodes[0].T
        if not all(episode.T == T for episode in episodes):
            raise ValueError("All episodes must have the same length.")

        # Save attributes
        self.__episodes = episodes
        self.__states = np.array([episode.states for episode in episodes])
        self.__observations = np.array(
            [episode.observations for episode in episodes]
        )
        self.__control_inputs = np.array(
            [episode.control_inputs for episode in episodes]
        )
        self.__disturbances = np.array(
            [episode.disturbances for episode in episodes]
        )
        self.__stage_costs = np.array(
            [episode.stage_costs for episode in episodes]
        )
        self.__accumulated_costs = np.array(
            [episode.accumulated_costs for episode in episodes]
        )
        self.__time_horizon_reached = np.array(
            [episode.time_horizon_reached for episode in episodes]
        )
        self.__terminal_costs = np.ma.array(
            data=[
                episode.terminal_cost if episode.terminal_cost is not None
                else np.nan for episode in episodes
            ],
            mask=~self.__time_horizon_reached,
        )

        # Make read-only
        self.__states.flags.writeable = False
        self.__observations.flags.writeable = False
        self.__control_inputs.flags.writeable = False
        self.__disturbances.flags.writeable = False
        self.__stage_costs.flags.writeable = False
        self.__accumulated_costs.flags.writeable = False

    # Properties
    @property
    def N(self) -> int:
        """ `int`: Number of episodes. """
        return len(self.control_inputs)

    @property
    def T(self) -> Timestep:
        """ `int`: Number of timesteps in each episode. """
        return len(self.control_inputs[0])

    @property
    def states(self) -> NDArray:
        """ `NDArray(N, T+1, ...)`: State trajectories. """
        return self.__states

    @property
    def observations(self) -> NDArray:
        """ `NDArray(N, T, ...)`: Observation trajectories. """
        return self.__observations

    @property
    def control_inputs(self) -> NDArray:
        """ `NDArray(N, T, ...)`: Control input trajectories. """
        return self.__control_inputs

    @property
    def disturbances(self) -> NDArray:
        """ `NDArray(N, T, ...)`: Disturbance trajectories. """
        return self.__disturbances

    @property
    def stage_costs(self) -> NDArray:
        """ `NDArray(N, T)`: Stage costs. """
        return self.__stage_costs

    @property
    def accumulated_costs(self) -> NDArray:
        """ `NDArray(N, T+1)`: Accumulated costs. """
        return self.__accumulated_costs

    @property
    def terminal_costs(self) -> np.ma.MaskedArray:
        """ `MaskedArray(N,)`: Terminal costs, masked when unavailable. """
        return self.__terminal_costs

    @property
    def time_horizon_reached(self) -> NDArray[np.bool_]:
        """
        `NDArray(N,)`: Whether the system time horizon was reached in each
        episode.
        """
        return self.__time_horizon_reached

    @property
    def total_costs(self) -> NDArray:
        """ `NDArray(N,)`: Total episode costs. """
        return self.accumulated_costs[:, -1]

    @property
    def average_total_cost(self) -> float:
        """ `float`: Average total cost across episodes. """
        return float(np.mean(self.total_costs))

    @property
    def avg_total_cost(self) -> float:
        """
        `float`: Alias for `average_total_cost`.
        """
        return self.average_total_cost

    @property
    def episodes(self) -> list[Episode]:
        """ `list[Episode]`: Individual episodes. """
        return self.__episodes

    # Methods
    def __len__(self) -> int:
        return self.N

    def __getitem__(self, idx: int) -> Episode:
        """ `Episode`: Return the episode at given index `idx`. """
        return self.episodes[idx]

    def __iter__(self):
        for idx in range(len(self)):
            yield self[idx]

    # Representations
    def __str__(self) -> str:
        return (
            f"Episodes(N={self.N}, T={self.T}, "
            f"avg_total_cost={self.avg_total_cost:.2f})"
        )

    def __repr__(self) -> str:
        return str(self)

    # Import and export
    @staticmethod
    def from_npz(
            filename: str | Path,
        ) -> Episodes:
        """
        Import the episodes trajectories from a `.npz` file.

        Args:
            filename: `str` or `Path` source `.npz` file.

        Returns:
            episodes: `Episodes` loaded from the file.
        """
        filename = Path(filename)
        if not filename.suffix == ".npz":
            raise ValueError("The input file must have a `.npz` extension.")
        if not filename.exists():
            raise FileNotFoundError(
                f"The input file `{filename}` does not exist."
            )
        data = np.load(filename, allow_pickle=True)
        if "terminal_cost" in data:
            raise ValueError(
                "The input file must contain the key `terminal_costs`, not "
                "`terminal_cost`, which is used for a single episode. Consider "
                "using `Episode.from_npz()` instead if loading a single "
                "`Episode`."
            )

        keys = ["states", "observations", "control_inputs", "disturbances",
                "stage_costs", "accumulated_costs",
                "terminal_costs_mask", "terminal_costs_data"]
        if not all(key in data for key in keys):
            raise ValueError(f"The input file must contain the keys {keys}.")

        if not all(isinstance(data[key], np.ndarray) for key in keys):
            raise ValueError(
                "All the arrays in the input file must be NumPy arrays."
            )

        if not all(len(data[key]) == len(data["states"]) for key in keys):
            raise ValueError("The number of episodes must match.")

        xs = data["states"]
        ys = data["observations"]
        us = data["control_inputs"]
        vs = data["disturbances"]
        gs = data["stage_costs"]
        cs = data["accumulated_costs"]
        g_Ts: MaskedArray = np.ma.array(
            data["terminal_costs_data"],
            mask=data["terminal_costs_mask"]
        ) # masked array (N,)

        shape_error = ValueError(
                "The states must have shape `(N, T+1, ...)`, "
                "the observations `(N, T, ...)`, "
                "the control inputs `(N, T, ...)`, "
                "the disturbances `(N, T, ...)`, "
                "the stage costs `(N, T, ...)`, "
                "the accumulated costs `(N, T+1, ...)`, and "
                "the terminal costs `(N,)`."
            )

        episodes = []
        for i, (x, y, u, v, g, c) in enumerate(zip(xs, ys, us, vs, gs, cs)):
            if not all(arr.ndim >= 2 for arr in [x, y, u, v]):
                raise shape_error

            T = len(u)
            if (
                not len(x) == T + 1
                or not len(y) == T
                or not len(u) == T
                or not len(v) == T
                or not len(g) == T
                or not len(c) == T + 1
            ):
                raise shape_error

            episode = Episode(
                states=x,
                observations=y,
                control_inputs=u,
                disturbances=v,
                stage_costs=g,
                accumulated_costs=c,
                terminal_cost=None if g_Ts.mask[i] else g_Ts[i],
            )
            episodes.append(episode)

        return Episodes(episodes)

    def export_npz(
            self,
            filename: str | Path,
        ) -> None:
        """
        Export the episodes as a `.npz` file. The file will contain the states,
        observations, control inputs, disturbances, stage costs and accumulated
        costs.

        Args:
            filename: `str` or `Path` destination `.npz` file.
        """
        filename = Path(filename)
        if not filename.suffix == ".npz":
            raise ValueError("The output file must have a `.npz` extension.")

        # Save the episodes trajectories to the file
        np.savez(
            filename,
            states=self.states,
            observations=self.observations,
            control_inputs=self.control_inputs,
            disturbances=self.disturbances,
            stage_costs=self.stage_costs,
            accumulated_costs=self.accumulated_costs,
            terminal_costs_data=self.terminal_costs.data, # masked array data
            terminal_costs_mask=self.terminal_costs.mask, # masked array mask
        )
