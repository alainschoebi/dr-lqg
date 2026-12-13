# NumPy
import numpy as np

# Python
from pathlib import Path

# DR-LQG
from drlqg.distributions import Normal
from drlqg.systems import LinearGaussianSystem, LinearZeroMeanGaussianSystem
from drlqg.controllers import HistoryAffineController
from drlqg.disturbances import StationaryNormalDisturbancesXVW
from drlqg.game import DRAffineStationaryGaussian1DGame
from drlqg.utils import OUT_FOLDER

# Logging
from alutils import get_logger
logger = get_logger(__name__)

# Logging configuration
import logging
logging.basicConfig(level=logging.DEBUG)
get_logger("matplotlib").setLevel(logging.WARNING)
get_logger("PIL").setLevel(logging.WARNING)

title_prefix = "Iterated Best Response - Affine Gaussian 1D - "
out_prefix = OUT_FOLDER / "iterated_best_response_affine_gaussian_1d_example"

# Example 1.1 - Affine Gaussian 1D Game
system = LinearGaussianSystem.from_lists(
    A_t = np.array([[[1.]],
                    [[1.]]]),
    B_t = np.array([[[0.0]],
                    [[1.0]]]),
    C_t = np.array([[[1.0]],
                    [[1.0]]]),
    Q_t = np.array([[[1.0]],
                    [[1.0]]]),
    P = np.array([[1.0]]),
    R_t = np.array([[[1.]],
                    [[0.1]]]),
    v_t = [Normal(), Normal()], # useless
    w_t = [Normal(), Normal()], # useless
)
game = DRAffineStationaryGaussian1DGame(
    system=system,
    x_reference=Normal(0, 0),
    v_reference=Normal(3, 1**2),
    w_reference=Normal(5, 4**2),
    r_x_bound=0,
    r_v_bound=9,
    r_w_bound=5,
)
game.solve_iterated_best_response(
    title=title_prefix + "Example 1.1",
    output_html=out_prefix.parent / f"{out_prefix.name}_1_1.html",
    max_num_iterations=10,
)

# Example 1.2 - Starting with initial disturbances
x_init, v_init, w_init = Normal(0, 0), Normal(0, 8**2), Normal(3, 7**2)
xvw_init = StationaryNormalDisturbancesXVW(x_init, v_init, w_init, system.T)
game.solve_iterated_best_response(
    title=title_prefix + "Example 1.2 (Starting with initial disturbances)",
    output_html=out_prefix.parent / f"{out_prefix.name}_1_2.html",
    disturbances_xvw_init=xvw_init,
    max_num_iterations=10,
)

# Example 1.3 - Starting with initial policy
U = np.array([[ 0.5, 0.],
              [-1.,  2.]])
q = np.array([-0.5, -0.5])
policy_init = HistoryAffineController.from_batch_representation(U, q, 1)
game.solve_iterated_best_response(
    title = title_prefix + "Example 1.3 (Starting with initial policy)",
    output_html=out_prefix.parent / f"{out_prefix.name}_1_3.html",
    policy_init=policy_init,
    max_num_iterations=10,
)

# Example 2.1 - Linear zero-mean Gaussian system
np.random.seed(0)
n, m, p, T = 1, 1, 1, 2
system = LinearZeroMeanGaussianSystem.random(n, m, p, T)
game = DRAffineStationaryGaussian1DGame(
    system=system,
    x_reference=Normal(0, 0),
    v_reference=Normal(0, 2**2),
    w_reference=Normal(0, 4**2),
    r_x_bound=0,
    r_v_bound=1,
    r_w_bound=5,
)
game.solve_iterated_best_response(
    title = title_prefix + "Example 2.1 (Linear zero-mean Gaussian system)",
    output_html=out_prefix.parent / f"{out_prefix.name}_2_1.html",
    max_num_iterations=10,
)

# Example 2.2 - Linear zero-mean Gaussian system with initial disturbances
x_init, v_init, w_init = Normal(0, 0), Normal(-0.5, 1.5**2), Normal(1, 3**2)
xvw_init = StationaryNormalDisturbancesXVW(x_init, v_init, w_init, system.T)
game.solve_iterated_best_response(
    title = title_prefix + "Example 2.2 (Linear zero-mean Gaussian system with initial disturbances)",
    output_html=out_prefix.parent / f"{out_prefix.name}_2_2.html",
    disturbances_xvw_init=xvw_init,
    max_num_iterations=10,
)

# Example 2.3 - Linear zero-mean Gaussian system with initial policy
policy_init = HistoryAffineController(
    np.array([[[[1]], [[0]]],
              [[[0]], [[1]]]]),
    np.array([[0],
              [0]])
)
game.solve_iterated_best_response(
    title = title_prefix + "Example 2.3 (Linear zero-mean Gaussian system with initial policy)",
    output_html=out_prefix.parent / f"{out_prefix.name}_2_3.html",
    policy_init=policy_init,
    max_num_iterations=10,
)
