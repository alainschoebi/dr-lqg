# Python
from pathlib import Path

# NumPy
import numpy as np
from numpy.typing import NDArray

# DR-LQG
from drlqg.distributions import Distribution
from drlqg.disturbances import StationaryZeroMeanNormalDisturbancesXVW
from drlqg.systems import LTIZeroMeanGaussianSystem,\
    LinearSystemCopyWithDisturbances
from drlqg.controllers import HistoryAffineController, LQGZeroMeanController
from drlqg.examples.pendulum.inverted_pendulum import InvertedPendulum
from drlqg.simulation import Simulation, Episodes
from drlqg.game import DRLinearStationaryZeroMeanGaussianGame
from drlqg.examples.pendulum.linearized_inverted_pendulum import \
    LinearizedInvertedPendulum

# Utils
from alutils import get_logger
logger = get_logger(__name__)

def analyze_game(
        game: DRLinearStationaryZeroMeanGaussianGame,
        physical_system: InvertedPendulum,
        physical_initial_state: Distribution | NDArray,
        folder: Path | str,
        n_frank_wolfe_iterations: int = 50,
        n_episodes: int = 1000,
        time_horizon_reduction: float = 1,
        extend_controller_to_infinite_horizon: bool = False,
        extended_infinite_horizon_linear_system: \
            LinearizedInvertedPendulum | None = None,
        extended_time_horizon: int = 500,
    ) -> tuple[
        StationaryZeroMeanNormalDisturbancesXVW,
        HistoryAffineController,
        Episodes,
        float
    ]:
    """
    TODO
    Args:

    Returns:
        worst_case_disturbances (StationaryZeroMeanNormalDisturbancesXVW):
            The worst-case disturbances computed for the game.
        robust_policy (HistoryAffineController):
            The robust policy computed for the game.
        costs (NDArray):
            Simulation costs under the physical disturbances `physical_xvw`.
        worst_case_cost (float):
            The expected cost of the robust policy under the worst-case
            disturbances.
    """
    # Validate inputs
    if not isinstance(game.system, LinearizedInvertedPendulum):
        raise ValueError("Game system must be a LinearizedInvertedPendulum.")
    if not physical_system.is_infinite_horizon:
        raise ValueError(
            "The physical system must be infinite horizon, since it will be "
            "used in simulation with an arbitrary horizon."
        )
    if not 0 <= time_horizon_reduction <= 1:
        raise ValueError("Time horizon reduction must be in the range [0, 1].")

    # File names
    folder = Path(folder)
    file_postfix = f"r_x_{game.r_x_bound:.3g}_" + \
                   f"r_v_{game.r_v_bound:.3g}_" + \
                   f"r_w_{game.r_w_bound:.3g}_" + \
                   f"T_{game.T}_" + \
                   f"n_iterations_{n_frank_wolfe_iterations}"
    robust_policy_filename = folder / f"fw_policy_{file_postfix}.npz"
    worst_case_disturbances_filename = folder /\
        f"fw_worst_case_disturbances_{file_postfix}.npz"

    # Compute robust LQG and worst-case disturbances if not already done
    if not robust_policy_filename.exists() or \
       not worst_case_disturbances_filename.exists():

        # Compute robust LQG and worst-case disturbances via Frank-Wolfe
        robust_policy, worst_disturbances = game.solve_max_min_via_frank_wolfe(
            max_num_iterations=n_frank_wolfe_iterations
        )

        # Save robust policy and worst-case disturbances
        robust_policy.export_npz(robust_policy_filename)
        worst_disturbances.export_npz(worst_case_disturbances_filename)

    # Load robust policy and worst-case disturbances if they already exist
    else:

        # Load worst-case disturbances
        worst_disturbances = \
            StationaryZeroMeanNormalDisturbancesXVW.from_npz(
                worst_case_disturbances_filename
            )

        # TODO -> leads to HistoryAffineController instead of LQGZeroMeanController -> explosion
        #robust_policy = HistoryAffineController.from_npz(
        #    robust_policy_filename
        #)

        # Build corresponding LQG controller
        system_vw = LinearSystemCopyWithDisturbances(
            game.system,
            worst_disturbances.v_t,
            worst_disturbances.w_t,
        )
        robust_policy = LQGZeroMeanController(
            system_vw, worst_disturbances.x
        )

    # Compute worst-case expected cost
    # TODO: of linear system, with short time horizon...
    worst_case_cost = game.expected_cost(robust_policy, worst_disturbances)
    logger.info(
        f"Worst-case expected cost of robust policy, i.e., under worst-case "
        f"disturbances: {worst_case_cost:.4e}."
    )

    if extend_controller_to_infinite_horizon:
        if extended_infinite_horizon_linear_system is None:
            raise ValueError(
                "If `extend_controller_to_infinite_horizon` is True, the "
                "`extended_infinite_horizon_linear_system` must be provided."
            )
        # Extend controller to infinite horizon
        system_v_w = LTIZeroMeanGaussianSystem.copy_with_disturbances(
            system=extended_infinite_horizon_linear_system,
            v_t=worst_disturbances.v_t,
            w_t=worst_disturbances.w_t,
        )
        robust_policy = LQGZeroMeanController(
            system_v_w, worst_disturbances.x
        )
        logger.info(
            f"Extended robust policy to infinite horizon "
            f"(initially for a horizon of {game.T} timesteps)."
        )

    # Simulation horizon
    if extend_controller_to_infinite_horizon:
        simulation_horizon = extended_time_horizon
        logger.info(
            f"Simulation horizon set to {simulation_horizon} timesteps."
            f"(controller extended to infinite horizon)."
        )
    else:
        simulation_horizon = int(time_horizon_reduction * game.T)
        logger.info(
            f"Simulation horizon set to {simulation_horizon} timesteps "
            f"(using time horizon reduction factor of "
            f"{time_horizon_reduction:.2f}.)"
        )

    # Create simulation
    simulation = Simulation(
        physical_system,
        robust_policy,
        physical_initial_state,
        simulation_horizon
    )

    # Run simulation
    episodes = simulation.run_n_episodes(n_episodes)

    return (
        worst_disturbances,
        robust_policy,
        episodes,
        worst_case_cost
    )
