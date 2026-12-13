# NumPy
import numpy as np
from numpy.typing import NDArray

def causality_mask(m: int, p: int, T: int) -> NDArray[np.bool_]:
    """
    Create a causality mask `M` of shape `(T, T, m, p)`.

    The entries `M[t, tau, :, :]` are False if `t < tau` and True otherwise.
    Hence, control gain matrices `U_t_tau` are causal if and only if
        U_t_tau[~M] == 0.

    Args:
        m: `int` control input dimension.
        p: `int` observation dimension.
        T: `int` finite time horizon.

    Returns:
        M: `NDArray(T, T, m, p)` causality mask.
    """
    lower_triangular_mask = np.tril(np.ones((T, T), dtype=bool)) # (T, T)
    M = np.full((T, T, m, p), fill_value=False, dtype=bool) # (T, T, m, p)
    M[lower_triangular_mask, :, :] = True
    return M

def causality_mask_batch(m: int, p: int, T: int) -> NDArray[np.bool_]:
    """
    Create a batch causality mask `M` of shape `(mT, pT)`.

    A batch control gain matrix `U` is causal if and only if `U[~M] == 0`.

    Args:
        m: `int` control input dimension.
        p: `int` observation dimension.
        T: `int` finite time horizon.

    Returns:
        M: `NDArray(mT, pT)` batch causality mask.
    """
    M = causality_mask(m, p, T) # (T, T, m, p)
    return M.swapaxes(1, 2).reshape(m*T, p*T) # (m*T, p*T)

def make_batch_U_causal(U: NDArray, T: int) -> None:
    """
    Make a batch control gain matrix `U` causal by setting all non-causal
    entries to zero in place.

    Args:
        U: `NDArray(mT, pT)` batch control gain matrix.
        T: `int` finite time horizon.
    """
    m, p = U.shape[0] // T, U.shape[1] // T
    M = causality_mask_batch(m, p, T) # (m*T, p*T)
    U[~M] = 0 # make the controller causal
    return None
