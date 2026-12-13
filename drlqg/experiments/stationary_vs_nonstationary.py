# DR-LQG
from drlqg.experiments.game_library import (
    library_linear_stationary_zero_mean_gaussian as library_stationary,
)

# Utils
from alutils import get_logger
logger = get_logger(__name__)

# Logging
import logging
logging.basicConfig(level=logging.INFO)

for name, game_setup in library_stationary.items():
    logger.info(
        f"Running stationary vs. nonstationary analysis for game setup " +
        f"`{name}`."
    )
    game_setup.stationary_vs_nonstationary()
