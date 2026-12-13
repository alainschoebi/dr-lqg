# DR-LQG
from drlqg.distributions import Normal
from drlqg.systems import LTIGaussianSystem
from drlqg.game import DRAffineStationaryGaussian1DGame

# Logging
from alutils import get_logger
logger = get_logger(__name__)

# Logging configuration
import logging
logging.basicConfig(level=logging.DEBUG)
get_logger("alutils").setLevel(logging.INFO)
get_logger("matplotlib").setLevel(logging.WARNING)
get_logger("PIL").setLevel(logging.WARNING)

# Define system
system = LTIGaussianSystem(
    A=1,
    B=1,
    C=1,
    Q=0,
    P=1,
    R=1,
    v=Normal(0, 0), # useless
    w=Normal(0, 0), # useless
    time_horizon=2
)

# Define game parameters
v_reference = Normal(0, 1)
w_reference = Normal(0, 1)
r_v_bound = 3
r_w_bound = 1

# Build the DR game
game = DRAffineStationaryGaussian1DGame(
    system=system,
    x_reference=Normal(0, 0),
    v_reference=v_reference,
    w_reference=w_reference,
    r_x_bound=0,
    r_v_bound=r_v_bound,
    r_w_bound=r_w_bound,
)

# Pick grid search parameters
# Note: in the 1D case `N_v_cov_theta` and `N_w_cov_theta` are irrelevant.
N = 11
grid_params = {
    "N_v_loc": N, "N_v_cov_eig": N, "N_v_cov_theta": 1,
    "N_w_loc": N, "N_w_cov_eig": N, "N_w_cov_theta": 1,
}

game.analyze_max_min_via_grid_search(
    grid_params=grid_params,
    visualize=True
)
