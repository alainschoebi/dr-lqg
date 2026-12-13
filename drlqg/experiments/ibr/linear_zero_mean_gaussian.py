# DR-LQG
from drlqg.experiments.game_library import (
    library_linear_stationary_zero_mean_gaussian as library_stationary,
    library_linear_nonstationary_zero_mean_gaussian as library_nonstationary
)
from drlqg.utils import OUT_FOLDER

# Utils
from alutils import get_logger
logger = get_logger(__name__)

# Logging
import logging
logging.basicConfig(level=logging.INFO)

for name, game_setup in library_stationary.items():
    logger.info(
        f"Running iterated best response for stationary game setup `{name}`."
    )
    game_setup.iterated_best_response(
        export_folder=OUT_FOLDER / f"ibr_stationary_{name}"
    )

for name, game_setup in library_nonstationary.items():
    logger.info(
        f"Running iterated best response for nonstationary game setup `{name}`."
    )
    game_setup.iterated_best_response(
        # Note: IBR visualization and exporting are not implemented
        visualize=False, export_folder=None,
    )
