# NumPy
import numpy as np

# DR-LQG
from drlqg import TimeHorizon

def validate_time_horizon(time_horizon: TimeHorizon) -> TimeHorizon:
    """
    Validate the time horizon, which must be a positive integer or `np.inf`.

    Args:
        time_horizon: `(int)` or `np.inf` time horizon.
    Raises:
        ValueError: If the time horizon is not a positive integer or `np.inf`.
    Returns:
        `TimeHorizon`: The validated time horizon.
    """
    if not(
        isinstance(time_horizon, float) and np.isinf(time_horizon) or \
        isinstance(time_horizon, int) and time_horizon > 0
    ):
        raise ValueError(
            "Time horizon must be a positive integer or `np.inf`."
        )
    return time_horizon
