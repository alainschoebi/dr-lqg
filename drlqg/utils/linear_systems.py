# NumPy
import numpy as np
from numpy.typing import NDArray

# SciPy
from scipy.linalg import expm
from scipy.integrate import quad

def continuous2discrete(A_c: NDArray, B_c: NDArray, C_c: NDArray,
                        dt: float) -> tuple[NDArray, NDArray, NDArray]:
    """
    Convert a continuous-time LTI system to a discrete-time LTI system using
    exact zero-order-hold discretization.

    Args:
        A_c: `NDArray(n, n)` continuous-time state matrix.
        B_c: `NDArray(n, m)` continuous-time control input matrix.
        C_c: `NDArray(p, n)` continuous-time observation matrix.
        dt: `float` sampling time.

    Returns:
        A_d: `NDArray(n, n)` discrete-time state matrix.
        B_d: `NDArray(n, m)` discrete-time control input matrix.
        C_d: `NDArray(p, n)` discrete-time observation matrix.
    """
    # Compute the discrete-time state matrix Ad
    A_d = expm(A_c * dt)

    # Compute the discrete-time input matrix Bd
    def integrand(tau):
        return expm(A_c * tau) @ B_c

    # Integrate element-wise for Bd
    B_d = np.zeros_like(B_c)
    for i in range(B_c.shape[0]):
        for j in range(B_c.shape[1]):
            B_d[i, j], _ = quad(lambda tau: integrand(tau)[i, j], 0, dt)

    # Discrete-time observation matrix remains the same
    C_d = C_c

    return A_d, B_d, C_d
