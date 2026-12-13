# Typing
from typing import Literal, Callable

def frank_wolfe_step_size(k: int) -> float:
    """
    `float`: step size for the Frank-Wolfe algorithm.

    At iteration `k ` the step size is:
       `2 / (2 + k)`
    where `k = 0, 1, 2, ...`.

    That is, the step sizes are `1, 2/3, 2/4, 2/5, ...`.

    Args:
        k: `int` the iteration number.

    Returns:
        step_size: `float` the step size for the Frank-Wolfe algorithm.
    """
    return 2 / (k + 2)

def partial_ibr_step_size(k: int) -> float:
    """
    `float`: step size for the partial IBR algorithm.

    At iteration `k` the step size is:
       `1 / (k + 1)`
    where `k = 0, 1, 2, ...`.

    That is, the step sizes are `1, 1/2, 1/3, 1/4, ...`.

    Args:
        k: `int` the iteration number.

    Returns:
        step_size: `float` the step size for the Partial IBR algorithm.
    """
    return 1 / (k + 1)

STEP_SIZES = Literal["one", "frank_wolfe", "partial_ibr"]

def get_step_size_function(name: STEP_SIZES) -> Callable[[int], float]:
    """
    Get the step size function for the given name.

    Args:
        name: `STEP_SIZES` the name of the step size function. Options are:
            - `"one"`: constant step size of 1.
            - `"frank_wolfe"`: Common Frank-Wolfe step size.
            - `"partial_ibr"`: Partial iterated best-response (IBR) step size.

    Returns:
        step_size_function: `Callable[[int], float]` the step size function.
    """
    step_size_functions = {
        "one": lambda k: 1.0,
        "frank_wolfe": frank_wolfe_step_size,
        "partial_ibr": partial_ibr_step_size,
    }

    if name not in step_size_functions:
        raise ValueError(
            f"Unknown step size function: {name}. "
            f"Available options are: {list(step_size_functions.keys())}."
        )

    return step_size_functions[name]
