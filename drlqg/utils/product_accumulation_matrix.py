# Typing
from typing import Callable, Optional

# NumPy
import numpy as np
from numpy.typing import NDArray

def product_accumulation_matrix(
        A_t: list[NDArray] | NDArray | Callable[[int], NDArray],
        T: Optional[int] = None
    ) -> NDArray:
    """
    Compute the product accumulation matrix for a sequence of square matrices.

    The product accumulation matrix `AA` is defined as follows:
             [               I              0      ...     0]
             [             A_0              I   0    ...   0]
        AA = [         A_1*A_0            A_1   I   0  ... 0]
             :                                             :
             [A_{T-1}*...*A_0 A_{T-1}*...*A_1      ...     I]

    Args:
        A_t: `list[NDArray(n, n)]`, `NDArray(T, n, n)`, `NDArray(n, n)`, or
             `Callable[[int], NDArray(n, n)]` transition matrices. A single
             matrix is repeated for every timestep.

    Optional Args:
        T: `int` number of timesteps. Required when `A_t` is a callable or a
           single matrix and otherwise must not be provided.

    Returns:
        AA: `NDArray(n(T+1), n(T+1))` product accumulation matrix.

    Note:
        If the provided time horizon `T` is zero, the function returns the
        the identity matrix of shape `(n, n)`.
    """

    # Convert A_t to a NumPy array
    if callable(A_t):
        if T is None:
            raise ValueError(
                "The argument `T` must be provided when `A_t` is a callable."
            )
        A_t = [A_t(t) for t in range(T)]
    elif isinstance(A_t, np.ndarray) and A_t.ndim ==2:
        if T is None:
            raise ValueError(
                "The argument `T` must be provided when `A_t` is a NumPy " + \
                "array with shape `(n,n)`."
            )
        A_t = [A_t for _ in range(T)]
    elif T is not None:
        raise ValueError(
            "The argument `T` must not be provided unless `A_t` is a " + \
            "callable or a NumPy array with shape `(n,n)`."
        )

    try:
        A_t = np.array(A_t)
    except:
        raise ValueError("A_t could not be converted to a NumPy array.")

    if len(A_t) == 0:
        if A_t.ndim == 3 and A_t.shape[1] == A_t.shape[2]:
            n = A_t.shape[1]
            return np.eye(n)
        else:
            raise ValueError(
                "A_t must be at least contain one element or be a NumPy " + \
                "array with shape (0, n, n)."
            )

    T, n = len(A_t), len(A_t[0])
    if not A_t.shape == (T, n, n):
        raise ValueError("A_t must be a list of 2D square matrices.")

    AA = np.eye(n*(T+1)) # (n(T+1), n(T+1))
    for t in range(T):
        AA[(t+1)*n:, :(t+1)*n][:n] = A_t[t] @ AA[t*n:, :(t+1)*n][:n]

        # Other option (1st)
        #A_left = AA[:, :(t+1)*n]
        #A_left[(t+1)*n:, :][:n, :] = self.A_t(t) @ A_left[t*n:, :][:n, :]

        # Other option (2nd)
        #AA[(t+1)*n:, :][:n] = self.A_t(t) @ AA[t*n:, :][:n]
        #np.fill_diagonal(AA, 1)

    return AA
