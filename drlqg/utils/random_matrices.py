# NumPy
import numpy as np
from numpy.typing import NDArray


def random_positive_semi_definite_matrix(d: int) -> NDArray:
    """
    Create a random positive semi-definite matrix.

    Args:
        d: `int` matrix dimension.

    Returns:
        A: `NDArray(d, d)` random positive semi-definite matrix.
    """
    L = np.random.rand(d, d)
    return L @ L.T
