# Python
import argparse

# DR-LQG
from drlqg.experiments.game_library import (
    library_linear_stationary_zero_mean_gaussian as library_stationary,
    library_linear_nonstationary_zero_mean_gaussian as library_nonstationary
)

# Utils
from alutils import get_logger
logger = get_logger(__name__)

# Logging
import logging
logging.basicConfig(level=logging.INFO)

# Argument parser
parser = argparse.ArgumentParser(description="Frank-Wolfe Experiments")
parser.add_argument(
    "--test", action="store_true", help="Run in test mode (auto-close window)."
)
parser.add_argument(
    "--max_num_iterations", type=int, default=1000,
    help="Maximum number of iterations."
)
parser.add_argument(
    "--stop_with_upper_bound", action="store_true", default=False,
    help="Stop the algorithm when the upper bound on the expected cost tends " +
         "to the current expected cost."
)
args = parser.parse_args()
max_num_iterations = args.max_num_iterations
stop_with_upper_bound = args.stop_with_upper_bound
if args.test:
    max_num_iterations = 20
    stop_with_upper_bound = True

# Stationary games
for name, game_setup in library_stationary.items():
    logger.info(f"Running Frank-Wolfe for stationary game setup `{name}`.")
    game_setup.frank_wolfe(max_num_iterations=max_num_iterations,
                           stop_with_upper_bound=stop_with_upper_bound)

# Nonstationary games
for name, game_setup in library_nonstationary.items():
    logger.info(f"Running Frank-Wolfe for nonstationary game setup `{name}`.")
    game_setup.frank_wolfe(max_num_iterations=max_num_iterations,
                           stop_with_upper_bound=stop_with_upper_bound)

# Stationary games with partial IBR step size
for name, game_setup in library_stationary.items():
    logger.info(
        f"Running Frank-Wolfe with partial IBR step size for stationary game "
        f"setup `{name}`."
    )
    game_setup.frank_wolfe_for_partial_ibr(
        max_num_iterations=max_num_iterations,
        stop_with_upper_bound=stop_with_upper_bound,
    )

# Frank-Wolfe to simulate iterated best reponse algorithm
for name, game_setup in library_stationary.items():
    logger.info(
        f"Running Frank-Wolfe for stationary game setup `{name}`, to " +
        f"simulate iterated best response using a constant step size of 1."
    )
    game_setup.frank_wolfe_for_ibr(max_num_iterations=max_num_iterations,
                                   stop_with_upper_bound=stop_with_upper_bound)
