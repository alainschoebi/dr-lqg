# Python
import subprocess

# DR-LQG
from drlqg.experiments.game_library import (
    library_linear_stationary_zero_mean_gaussian as library_stationary,
)
from drlqg.utils import OUT_FOLDER

# Utils
from alutils import get_logger
logger = get_logger(__name__)

# Logging
import logging
logging.basicConfig(level=logging.INFO)

PRESENTATION_FOLDER = OUT_FOLDER / "presentation"
if PRESENTATION_FOLDER.exists():
    raise FileExistsError(
        "Presentation folder `out/presentation` already exists. "
        "Please delete first."
    )
PRESENTATION_FOLDER.mkdir(exist_ok=False)

library_stationary["2d_e"].frank_wolfe(
    max_num_iterations=100, export=PRESENTATION_FOLDER / "fw_2d_e",
)
library_stationary["2d_e"].iterated_best_response(
    max_num_iterations=100, export_folder=PRESENTATION_FOLDER / "ibr_2d_e",
)

# Pendulum robust plots
(PRESENTATION_FOLDER / "robust_pendulum").mkdir()
subprocess.run(
    [
        "python", "-m", "drlqg.examples.pendulum.robust",
        "--output_folder", str(PRESENTATION_FOLDER / "robust_pendulum"),
        "--n_episodes", "500",
        "--n_frank_wolfe_iterations", "50",
        "--time_horizon", "450",
    ],
    timeout=None,
)
