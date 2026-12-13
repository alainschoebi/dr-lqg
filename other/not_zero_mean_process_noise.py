# NumPy
import numpy as np

# Matplotlib
import matplotlib.pyplot as plt

# DR-LQG
from drlqg.distributions import Normal, Distribution
from drlqg.systems import LTIGaussianSystem
from drlqg.game import DRAffineStationaryGaussian1DGame
from drlqg.disturbances import StationaryNormalDisturbancesXVW
from drlqg.utils import OUT_FOLDER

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
    B=0.05,
    C=1,
    Q=1,
    P=1,
    R=0.5,
    v=Normal(0, 0), # useless
    w=Normal(0, 0), # useless
    time_horizon=2
)

# Define game parameters
v_reference = Normal(0, 2)
w_reference = Normal(0, 1)
r_v_bound = 3
r_w_bound = 1
x_0_distribution = Normal(0, 0)

# Build the DR game
game = DRAffineStationaryGaussian1DGame(
    system=system,
    x_reference=x_0_distribution,
    v_reference=v_reference,
    w_reference=w_reference,
    r_x_bound=0,
    r_v_bound=r_v_bound,
    r_w_bound=r_w_bound,
)

#game.analyze_max_min_via_grid_search(

#game.symbolic_max_min_analysis()

W_max = (game.w_reference.std + game.r_w_bound)**2

V_max = (game.v_reference.std + game.r_v_bound)**2
V_min = max(0, game.v_reference.std - game.r_v_bound)**2

def max_min_V(V: float) -> float:

    if V < V_min or V > V_max:
        raise ValueError()

    v_bar = np.sqrt(game.r_v_bound**2 - (np.sqrt(V) - np.sqrt(game.v_reference.cov.item()))**2)

    v = Normal(v_bar, V)
    w = Normal(0, W_max)

    assert abs(Distribution.wasserstein_distance(v.to_ndarray_distribution(), game.v_reference) - game.r_v_bound)  < 1e-4

    xvw = StationaryNormalDisturbancesXVW(x_0_distribution, v, w, system.T)
    policy = game.best_policy_responses_to_disturbances(xvw)[0]
    J = game.expected_cost(policy, xvw)
    return J

VV = np.linspace(V_min, V_max, 100)
JJ = [max_min_V(V) for V in VV]
plt.plot(VV, JJ)
plt.savefig(OUT_FOLDER / "not_zero_mean_process_noise.png")

# Pick grid search parameters
# Note: in the 1D case `N_v_cov_theta` and `N_w_cov_theta` are irrelevant.
grid_params_max_min = {
    "N_v_loc": 19, "N_v_cov_eig": 19, "N_v_cov_theta": 1,
    "N_w_loc": 3, "N_w_cov_eig": 3, "N_w_cov_theta": 1,
}
grid_params_br = {
    "N_v_loc": 1, "N_v_cov_eig": 1, "N_v_cov_theta": 1,
    "N_w_loc": 1, "N_w_cov_eig": 1, "N_w_cov_theta": 1,
}

game.analyze_max_min_via_grid_search(
    grid_params_max_min=grid_params_max_min,
    grid_params_br=grid_params_br,
)

print("over")
