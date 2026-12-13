# NumPy
import numpy as np
from numpy.typing import NDArray

# SciPy
import scipy as sp

# Utils
from alutils import get_logger
logger = get_logger(__name__)


def force_psd(A: NDArray) -> NDArray:
    """
    Force a matrix to be symmetric positive semi-definite by clipping its
    eigenvalues to be non-negative.

    Args:
        A: `NDArray(n, n)` input matrix.

    Returns:
        A_psd: `NDArray(n, n)` symmetric positive semi-definite matrix.
    """
    # Warning if A does not appear to be symmetric
    if not np.isclose(A, A.T, rtol=1e-5, atol=1e-5).all():
        A_norm = np.maximum((np.abs(A) + np.abs(A.T)) / 2, 2e-8)
        relative_difference = np.abs(A - A.T) / A_norm
        i, j = np.unravel_index(
            np.argmax(relative_difference), relative_difference.shape
        )
        logger.warning(
            f"The {A.shape} input matrix in `force_psd` does not appear to be "
            "symmetric. Largest off-diagonal relative difference is "
            f"{np.max(relative_difference) * 100:.2f}% "
            f"(i.e., {A[i, j]:.5e}  vs. {A[j, i]:.5e})."
        )

    A_sym = (A + A.T) / 2  # Ensure symmetry
    D, P = sp.linalg.eigh(A_sym)

    # Warning if A does not appear to be positive semi-definite
    d_min = D.min()
    if d_min < 0 and -d_min / max(1, D.max()) > 1e-5:
        logger.warning(
            f"The {A.shape} input matrix in `force_psd` does not appear to be "
            f"positive semi-definite. There are some rather strong negative "
            f"eigenvalues compared to the maximum eigenvalue. Found minimum "
            f"eigenvalue {d_min:.5e}, while the maximum eigenvalue is "
            f"{D.max():.5e}."
        )

    D_clipped = np.clip(D, 0, None)
    A_psd = P @ np.diag(D_clipped) @ P.T
    A_psd = (A_psd + A_psd.T) / 2  # Ensure symmetry again
    return A_psd
