# Python
import argparse

# DR-LQG
from drlqg.distributions import Normal
from drlqg.utils import OUT_FOLDER

# DR-LQG Pendulum
from drlqg.examples.pendulum.config import CONFIG_PENDULUM
from drlqg.examples.pendulum.inverted_pendulum import InvertedPendulum
from drlqg.examples.pendulum.robust.scenario import \
    run_pendulum_scenario

# Utils
from alutils import get_logger
logger = get_logger(__name__)

# Logging
import logging

if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(
        description="Robust LQG experiment on the inverted pendulum."
    )
    parser.add_argument(
        "--physical_pendulum", type=str,
        default=str(CONFIG_PENDULUM / "v_high_w_low.yaml"),
        help="Physical pendulum configuration file (default: config/v_high_w_low.yaml)."
    )
    parser.add_argument(
        "--initial_state", type=str,
        default=str(CONFIG_PENDULUM / "initial_state.yaml"),
        help="Initial state distribution file (default: config/initial_state.yaml)."
    )
    parser.add_argument(
        "-T", "--time_horizon", type=int, default=100,
        help="Time horizon of the experiment (default: 100)."
    )
    parser.add_argument(
        "--reference_v", type=str,
        default=str(CONFIG_PENDULUM / "reference_v.yaml"),
        help="Reference process distribution file (default: config/reference_v.yaml)."
    )
    parser.add_argument(
        "--reference_w", type=str,
        default=str(CONFIG_PENDULUM / "reference_w.yaml"),
        help="Reference process distribution file (default: config/reference_w.yaml)."
    )
    parser.add_argument(
        "--r_v_bound", type=float, default=0.062,
        help="Ambiguity bound associated to the process noise (default: 0.062)."
    )
    parser.add_argument(
        "--r_w_bound", type=float, default=0.11,
        help="Ambiguity bound associated to the measurement noise (default: 0.11)."
    )
    parser.add_argument(
        "-o", "--output_folder", type=str,
        default=str(OUT_FOLDER / "robust_pendulum"),
        help="Output folder for the experiment data (default: out/robust_pendulum)."
    )
    parser.add_argument(
        "--n_frank_wolfe_iterations", type=int, default=50,
        help="Number of Frank-Wolfe iterations to compute the robust policy (default: 50)."
    )
    parser.add_argument(
        "--n_episodes", type=int, default=10,
        help="Number of episodes to simulate (default: 10)."
    )
    args = parser.parse_args()

    # Non-linear physical pendulum
    physical_pendulum = InvertedPendulum.from_yaml(
        filename=args.physical_pendulum,
    )

    # Reference disturbances
    reference_v = Normal.from_yaml(args.reference_v)
    reference_w = Normal.from_yaml(args.reference_w)

    # Initial state
    initial_state = Normal.from_yaml(args.initial_state)

    # Run robust pendulum experiment
    logger.info(
        "Running robust pendulum experiment on the linear pendulum..."
    )
    run_pendulum_scenario(
        physical_pendulum=physical_pendulum,
        initial_state=initial_state,
        T=args.time_horizon,
        reference_v=reference_v,
        reference_w=reference_w,
        r_v_bound=args.r_v_bound,
        r_w_bound=args.r_w_bound,
        output_folder=args.output_folder,
        n_frank_wolfe_iterations=args.n_frank_wolfe_iterations,
        n_episodes=args.n_episodes,
    )
