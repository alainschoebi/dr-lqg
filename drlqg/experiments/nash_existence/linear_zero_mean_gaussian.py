# Python
import argparse
from tqdm import tqdm

# NumPy
import numpy as np

# DR-LQG
from drlqg.distributions import Normal
from drlqg.systems import LinearZeroMeanGaussianSystem
from drlqg.game import DRLinearStationaryZeroMeanGaussianGame

# Logging
import logging
from alutils import get_logger

def random_cov(d: int, eps: float) -> np.ndarray:
    """ Generate a random positive definite covariance matrix. """
    A = np.random.rand(d, d)
    return A @ A.T + eps * np.eye(d)

def random_game(eps: float = 0.1) \
    -> DRLinearStationaryZeroMeanGaussianGame:
    """ Generate a random DRLinearStationaryZeroMeanGaussianGame game. """
    # System and parameters
    n = int(np.random.randint(1, 3))
    m = int(np.random.randint(1, 10))
    p = int(np.random.randint(1, 3))
    T = int(np.random.randint(1, 15))

    system = LinearZeroMeanGaussianSystem.random(n, m, p, T)

    v_reference = Normal(np.zeros(n), random_cov(n, eps))
    w_reference = Normal(np.zeros(p), random_cov(p, eps))
    r_v_bound = np.random.rand() * 10 + eps
    r_w_bound = np.random.rand() * 10 + eps
    x_0_distribution = Normal(np.zeros(n), np.zeros((n, n)))

    # Build the DR game
    game = DRLinearStationaryZeroMeanGaussianGame(
        system=system,
        x_reference=Normal(np.zeros(n), np.zeros((n, n))),
        v_reference=v_reference,
        w_reference=w_reference,
        r_x_bound=0,
        r_v_bound=r_v_bound,
        r_w_bound=r_w_bound,
    )
    return game

def nash_existence_check(
        game: DRLinearStationaryZeroMeanGaussianGame,
        grid_params: dict[str, int],
        iteration: int,
        logger: logging.Logger,
        attempt: int = 1,
        max_num_attempts: int = 5,
        rtol: float = 1e-2,
        atol: float = 1e-2,
    ) -> bool:
    """
    Check if the provided game admits a Nash equilibrium using a max-min
    analysis via grid search.

    If the game does not admit a Nash equilibrium, the function will use a finer
    grid to allow for a more refined second attempt.
    """
    # System dimensions
    n, m, p, T = game.system.dim

    # Analyze the max-min problem via grid search
    max_min_result, br_result = game.analyze_max_min_via_grid_search(
        grid_params=grid_params,
        visualize=False
    )

    # Unpack results
    max_min_v_w, max_min_cost, max_min_costs = max_min_result
    br_v_w, br_cost, br_costs = br_result

    # Verify Nash equilibrium existence
    is_nash = np.isclose(br_cost, max_min_cost, rtol=rtol, atol=atol)

    iteration_text = f"Iteration {iteration}" + \
                     (f" (attempt {attempt})" if attempt > 1 else "")
    if is_nash:
        logger.info(
            f"{iteration_text}: Nash equilibrium exists. ✅ " + \
            f"({max_min_cost:.2f} vs {br_cost:.2f})."
        )
        return True
    else:
        logger.debug(
            f"{iteration_text}: Nash equilibrium does not seem " + \
            f"to exist. ❓\n" + \
            f"  - Max-min cost: {max_min_cost:.2f}\n" + \
            f"  - BR cost: {br_cost:.2f}\n" + \
            f"  - Max-min v: {max_min_v_w[0]}, w: {max_min_v_w[1]}\n" + \
            f"  - BR v: {br_v_w[0]}, w: {br_v_w[1]}\n" + \
            f"  - System: n={n}, m={m}, p={p}, T={T}\n"
            f"  ==> Attempting a finer grid search...\n"
        )

        # Next attempt with finer grid search
        #finer_grid_params = grid_params.copy()
        finer_grid_params = {
            "N_v_cov_eig": 2 * grid_params["N_v_cov_eig"] + 1,
            "N_v_cov_theta": 2 * grid_params["N_v_cov_theta"] + 1,
            "N_w_cov_eig": 2 * grid_params["N_w_cov_eig"] + 1,
            "N_w_cov_theta": 2 * grid_params["N_w_cov_theta"] + 1,
        }
        if n == 1:
            finer_grid_params["N_v_cov_eig"] = 3
            finer_grid_params["N_v_cov_theta"] = 1
        if p == 1:
            finer_grid_params["N_w_cov_eig"] = 3
            finer_grid_params["N_w_cov_theta"] = 1

        # Maximal number of attempts
        if attempt >= max_num_attempts:
            logger.warning(
                f"Iteration {iteration}: Nash equilibrium does not seem to " +
                f"exist. ❌ Iteration has reached maximmal number of " +
                f"attempts ({max_num_attempts})."
            )
            return False

        return nash_existence_check(
            game=game,
            grid_params=finer_grid_params,
            iteration=iteration,
            logger=logger,
            attempt=attempt + 1,
            max_num_attempts=max_num_attempts,
        )

if __name__ == "__main__":

    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Check Nash equilibrium existence of games of type " +
                    "`DRLinearStationaryZeroMeanGaussianGame` via a max-min " +
                    "analysis using grid search.")
    parser.add_argument(
        "--n",
        type=int,
        default=1,
        help="Number of checks."
    )
    parser.add_argument(
        "--max_num_attempts",
        type=int,
        default=5,
        help="Maximum number of grid refinement attempts for Nash existence " +
             "check."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--grid_params",
        type=dict,
        default={
            "N_v_cov_eig": 11,
            "N_v_cov_theta": 11,
            "N_w_cov_eig": 11,
            "N_w_cov_theta": 11,
        },
        help="Grid search parameters."
    )
    parser.add_argument(
        "--logfile",
        type=str,
        default="log/nash_linear_zero_mean_check.md",
        help="Log file path."
    )
    args = parser.parse_args()

    # Random seed
    if not args.seed is None:
        np.random.seed(args.seed)

    # Set up logging
    logger = get_logger(__name__, log_file=args.logfile)

    # Logging configuration
    n = args.n
    logging.basicConfig(level=logging.DEBUG)
    get_logger("drlqg").setLevel(logging.WARNING)
    get_logger("alutils").setLevel(logging.WARNING)
    get_logger("matplotlib").setLevel(logging.WARNING)
    get_logger("PIL").setLevel(logging.WARNING)

    logger.info(
        f"Starting Nash equilibrium existence checks:\n" +
        f"  - Number of checks: {n}\n" +
        f"  - Maximal number of refinement attempts: {args.max_num_attempts}\n"+
        f"  - Grid search parameters: {args.grid_params}\n" +
        f"  - Log file: {args.logfile}\n"
    )

    # Run checks
    not_nash = 0
    for i in tqdm(range(n), desc="Nash exisence check", unit="check"):
        game = random_game()
        is_nash = nash_existence_check(
            game=game, grid_params=args.grid_params,
            iteration=i, logger=logger, max_num_attempts=args.max_num_attempts
        )
        if not is_nash:
            not_nash += 1

    # End of checks
    logger.info("Successfully completed all Nash equilibrium checks.")
    logger.info(
        f"{not_nash} out of {n} game setups ({not_nash/n:.1f}%) failed to " +
        "admit a Nash equilibrium."
    )
