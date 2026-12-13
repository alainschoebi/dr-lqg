# NumPy
import numpy as np
from numpy.typing import NDArray

# Python
from pathlib import Path
from datetime import datetime
import argparse

# YAML
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap

# DR-LQG
from drlqg.distributions import Normal, Uniform
from drlqg.utils import OUT_FOLDER, LOG_FOLDER

# DR-LQG Pendulum
from drlqg.examples.pendulum.config import CONFIG_PENDULUM
from drlqg.examples.pendulum.inverted_pendulum import InvertedPendulum
from drlqg.examples.pendulum.robust.scenario import \
    run_pendulum_scenario

# Utils
from alutils import get_logger

# Logging
import logging
logging.basicConfig(level=logging.INFO)

def cov_sample_rot(cov_ref: NDArray, ratio: float = 4):
    if not ratio >= 1:
        raise ValueError("Ratio must be greater or equal to 1.")

    n = len(cov_ref)
    if not cov_ref.shape == (n, n):
        raise ValueError("Input covariance matrix must be square.")

    if not np.allclose(cov_ref, cov_ref.T) or \
       not np.linalg.eigvalsh(cov_ref).min() > -1e-10:
        raise ValueError(
            "The reference covariance matrix must be symmetric positive semi-"
            "definite."
        )

    d, P = np.linalg.eigh(cov_ref)

    # Build random orthogonal matrix U
    theta = Uniform(0, 2*np.pi).sample(n*(n+1)//2)
    U = np.eye(n)
    count = 0 # counter for theta angles
    for i in range(n):
        for j in range(i+1, n):
            R = np.eye(n)
            c, s = np.cos(theta[count]), np.sin(theta[count])
            R[[i, i, j, j], [i, j, i, j]] = c, -s, s, c
            U = U @ R
            count += 1

    noisy = U @ np.diag(Uniform(1/ratio, ratio).sample(n)) @ U.T

    cov_sample = P @ np.diag(np.sqrt(d)) @ noisy @ np.diag(np.sqrt(d)) @ P.T

    return cov_sample

def cov_sample_log(cov_ref: NDArray, std: float = 1):
    if not std >= 0:
        raise ValueError("Standard deviation must be non-negative.")

    n = len(cov_ref)
    if not cov_ref.shape == (n, n):
        raise ValueError("Input covariance matrix must be square.")

    if not np.allclose(cov_ref, cov_ref.T) or \
       not np.linalg.eigvalsh(cov_ref).min() > -1e-10:
        raise ValueError(
            "The reference covariance matrix must be symmetric positive semi-"
            "definite."
        )

    # Positive definite
    if np.linalg.eigvalsh(cov_ref).min() > 1e-8:
        L_ref = np.linalg.cholesky(cov_ref)
    # Positive semi-definite
    else:
        L_ref = np.linalg.cholesky(cov_ref + 1e-8 * np.eye(n))

    # Lower triangular indices
    ii = np.tril_indices(n)
    L_tril_ref = L_ref[ii]

    # Normal distribution over lower triangular elements
    L_tril_normal = Normal(L_tril_ref, std**2 * np.eye(len(L_tril_ref)))

    # Sample and construct L
    L_tril_sample = L_tril_normal.sample()
    L_sample = np.zeros((n, n))
    L_sample[ii[0], ii[1]] = L_tril_sample

    cov_sample = L_sample @ L_sample.T

    # Ensure positive definiteness
    if np.linalg.eigvalsh(cov_sample).min() < 1e-8:
        cov_sample += 1e-8 * np.eye(n)
        logger.debug(
            "Clipped covariance matrix to force positive definiteness (>0)."
        )

    return cov_sample

# Argument parser
parser = argparse.ArgumentParser(
    description="Robust Pendulum Experiment with Random Parameters"
)
parser.add_argument(
    "--n_episodes", type=int, default=500, help="Number of episodes"
)
parser.add_argument(
    "--n_fw_iterations", type=int, default=25,
    help="Number of Frank-Wolfe iterations"
)
parser.add_argument(
    "--time_horizon", type=int, default=450,
    help="Time horizon of the system and simulation"
)
parser.add_argument(
    "--parameters_mean", type=str, default="ref_equal_physical_hard",
    help="The folder name containing the mean parameters located at `config/pendulum/parameters_mean/<folder_name>`"
)
parser.add_argument(
    "-o", "--output_folder", type=str,
    default=str(OUT_FOLDER / "figure3" / "raw"),
    help="Output folder for saving results"
)
parser.add_argument(
    "--visualize_disturbances_only", action="store_true",
    help="Only visualize disturbances without running the experiment"
)
parser.add_argument(
    "--linear_pendulum_in_sim", action="store_true",
    help="Use the linearized pendulum system in the simulation (instead of the non-linear system)"
)
parser.add_argument(
    "--task_id", type=int, default=-1,
    help="Task ID useful for parallel execution to avoid timestamps collisions"
)
parser.add_argument(
    "--initial_state_cov_std", type=float, default=0.01,
    help="The standard deviation used in the distribution over covariance matrices for the initial state distribution."
)
parser.add_argument(
    "--reference_cov_v_std", type=float, default=0.01,
    help="The standard deviation used in the distribution over covariance matrices for the reference process noise distribution."
)
parser.add_argument(
    "--reference_cov_w_std", type=float, default=0.01,
    help="The standard deviation used in the distribution over covariance matrices for the reference measurement noise distribution."
)
parser.add_argument(
    "--physical_cov_v_std", type=float, default=0.01,
    help="The standard deviation used in the distribution over covariance matrices for the physical process noise distribution."
)
parser.add_argument(
    "--physical_cov_w_std", type=float, default=0.01,
    help="The standard deviation used in the distribution over covariance matrices for the physical measurement noise distribution."
)
parser.add_argument(
    "--r_v_bound_min", type=float, default=0.01,
    help="The minimum value of the Wasserstein ambiguity radius r_v for the process noise."
)
parser.add_argument(
    "--r_v_bound_max", type=float, default=0.1,
    help="The maximum value of the Wasserstein ambiguity radius r_v for the process noise."
)
parser.add_argument(
    "--r_w_bound_min", type=float, default=0.01,
    help="The minimum value of the Wasserstein ambiguity radius r_w for the measurement noise."
)
parser.add_argument(
    "--r_w_bound_max", type=float, default=0.1,
    help="The maximum value of the Wasserstein ambiguity radius r_w for the measurement noise."
)
args = parser.parse_args()


# Parse arguments
N_EPISODES = args.n_episodes
N_FW_ITERATIONS = args.n_fw_iterations
T = args.time_horizon # in number of timesteps
SAVE_FOLDER = Path(args.output_folder)
VISUALIZE_DISTURBANCES_ONLY = args.visualize_disturbances_only
LINEAR_PENDULUM_IN_SIM = args.linear_pendulum_in_sim
TASK_ID = args.task_id
PARAMETERS_MEAN_FOLDER = \
    CONFIG_PENDULUM / "parameters_mean" / args.parameters_mean
#cov_sample = lambda cov, std: cov_sample_rot(cov)
cov_sample = lambda cov, std: cov_sample_log(cov, std)

def current_timestamp() -> str:
    now = datetime.now()
    timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
    timestamp += f"-{now.microsecond//1000:03d}"
    if not TASK_ID == -1:
        timestamp += f"_id_{TASK_ID}"
    return timestamp

# Logger
logger = get_logger(
    __name__, log_file=LOG_FOLDER / f"loop_{current_timestamp()}.log"
)

if not PARAMETERS_MEAN_FOLDER.exists():
    logger.error(
        f"The folder containing the parameters mean `{PARAMETERS_MEAN_FOLDER} "
        f"does not exist. Exiting."
    )
    exit(1)
logger.info(
    f"Using the parameters contained in the folder `{PARAMETERS_MEAN_FOLDER}` "
    f"as mean parameters for the random parameters."
)
if VISUALIZE_DISTURBANCES_ONLY:
    logger.info(
        "**Visualizing disturbances only. That is, no robust policy is "
        "computed and no simulations are performed.**"
    )

# Create output folder if necessary
if not SAVE_FOLDER.exists():
    try:
        SAVE_FOLDER.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        logger.error(f"Failed to create output folder: {e}")

# Distribution over initial state covariance matrices
initial_state_cov_mean = \
    Normal.from_yaml(PARAMETERS_MEAN_FOLDER / "initial_state.yaml").cov

# Distributions over reference noise covariance matrices
reference_cov_v_mean = \
    Normal.from_yaml(PARAMETERS_MEAN_FOLDER / "reference_v.yaml").cov
reference_cov_w_mean = \
    Normal.from_yaml(PARAMETERS_MEAN_FOLDER / "reference_w.yaml").cov

# Distributions over ambiguity radii
r_v_bound_s = Uniform(args.r_v_bound_min, args.r_v_bound_max)
r_w_bound_s = Uniform(args.r_w_bound_min, args.r_w_bound_max)

# Distributions over physical noise covariance matrices
physical_pendulum_mean = \
    InvertedPendulum.from_yaml(PARAMETERS_MEAN_FOLDER / "physical.yaml")

physical_cov_v_mean = physical_pendulum_mean._v.cov
physical_cov_w_mean = physical_pendulum_mean._w.cov

i = 0
while True:

    # Initial state
    r_x_bound = 0
    cov_x = cov_sample(initial_state_cov_mean, args.initial_state_cov_std)
    initial_state = Normal(cov=cov_x)

    # Reference noise distributions
    cov_v = cov_sample(reference_cov_v_mean, args.reference_cov_v_std)
    cov_w = cov_sample(reference_cov_w_mean, args.reference_cov_w_std)
    reference_v = Normal(cov=cov_v)
    reference_w = Normal(cov=cov_w)

    # Ambiguity radii
    r_v_bound = r_v_bound_s.sample()
    r_w_bound = r_w_bound_s.sample()

    # Build physical pendulum
    config = physical_pendulum_mean.config_dict()
    physical_cov_v = cov_sample(physical_cov_v_mean, args.physical_cov_v_std)
    physical_cov_w = cov_sample(physical_cov_w_mean, args.physical_cov_w_std)
    config["disturbances"]["v_cov"] = physical_cov_v
    config["disturbances"]["w_cov"] = physical_cov_w
    physical_pendulum = InvertedPendulum(config=config)

    # Description
    description = ""

    # Timestamp string
    timestamp = current_timestamp()

    # Log
    logger.info(f"Iteration {i} with timestamp: {timestamp}. {description}")

    # Output experiment folder
    experiment_folder = SAVE_FOLDER / timestamp
    experiment_folder.mkdir()

    # Save parameters
    params = CommentedMap()

    params["metadata"] = CommentedMap()
    params["metadata"]["timestamp"] = timestamp
    params["metadata"]["iteration"] = i
    params["metadata"]["description"] = description
    params["metadata"]["output_folder"] = str(SAVE_FOLDER)

    params["parameters"] = CommentedMap()
    params["parameters"]["time_horizon"] = T
    params["parameters"]["n_episodes"] = N_EPISODES
    params["parameters"]["n_frank_wolfe_iterations"] = N_FW_ITERATIONS

    params["physical"] = CommentedMap()
    params["physical"]["v_cov"] = physical_cov_v.tolist()
    params["physical"]["w_cov"] = physical_cov_w.tolist()

    params["reference"] = CommentedMap()
    params["reference"]["v_cov"] = reference_v.cov.tolist()
    params["reference"]["w_cov"] = reference_w.cov.tolist()

    params["initial_state"] = CommentedMap()
    params["initial_state"]["x_cov"] = initial_state.cov.tolist()

    params["radii"] = CommentedMap()
    params["radii"]["r_v_bound"] = r_v_bound
    params["radii"]["r_w_bound"] = r_w_bound

    # Save parameters to `.yaml` file
    yaml = YAML()
    with open(experiment_folder / "params.yaml", "w") as f:
        yaml.dump(params, f)

    # Run experiment
    run_pendulum_scenario(
        physical_pendulum=physical_pendulum,
        initial_state=initial_state,
        T=T,
        reference_v=reference_v,
        reference_w=reference_w,
        r_v_bound=r_v_bound,
        r_w_bound=r_w_bound,
        description=description,
        output_folder=experiment_folder,
        n_episodes=N_EPISODES,
        n_frank_wolfe_iterations=N_FW_ITERATIONS,
        only_disturbances_visualization=VISUALIZE_DISTURBANCES_ONLY,
        use_linearized_pendulum_in_simulation=LINEAR_PENDULUM_IN_SIM,
    )

    # Increment index
    i += 1
