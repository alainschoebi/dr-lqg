# Typing
from typing import Literal, cast

# NumPy
import numpy as np
from numpy.typing import NDArray

# SciPy
import scipy as sp

# DR-LQG
from drlqg.systems.linear import LinearSystem
from drlqg.utils import causality_mask_batch, make_batch_U_causal

# Utils
from alutils import RuntimeUnreachableError

def compute_batch_Uq_purified_outputs_approaches(
        U_y: NDArray, q_y: NDArray,
        init_model_state: NDArray,
        system: LinearSystem,
        *,
        approach: Literal[1, 2, 3, 4, 5, 6, 7],
        return_S_s: bool = False,
    ) -> tuple[NDArray, NDArray] | \
            tuple[NDArray, NDArray, NDArray, NDArray]:
    r"""
    Compute matrices `U_eta`, `q_eta` such that u = U_eta @ eta + q_eta,
    where:
        u = (u_0, u_1, ..., u_{T-1}) in R^{mT},
        eta = (eta_0, eta_1, ..., eta_{T-1}) in R^{pT}.

    Args:
        U: `(m*T, p*T)` matrices U_{t, tau}.
        q: `(m*T,)` q_t.
        init_model_state: `(n,)` initial state vector of the model, commonly
                          denoted by \hat x_0.
        system: `LinearSystem` system.

    Optional Args:
        return_S_s: `bool` if True, the function will return the matrices `S`
                    and `s` used in the transformation. Default is False.
        approach: `Literal[-1, 1, 2, 3, 4, 5, 6, 7]` approach to use for the
                  transformation. Default is -1 (most recent).
    Returns:
        U_eta: `(mT, pT)` batch control gain matrix.
        q_eta: `(mT,)` batch control offset vector.

    Note:
        The importance of the `init_model_state` should not be neglected as it
        will affect the output vector `q_eta`.
    """
    if not isinstance(system, LinearSystem):
        raise NotImplementedError(
            "The transformation (U_y, q_y) to (U_eta, q_eta) is only " + \
            "defined for systems of type `LinearSystem`."
        )
    n, m, p, T = system.dim
    if not U_y.shape == (m*T, p*T) or not q_y.shape == (m*T,):
        raise ValueError(
            "The dimensions of `U_y` and `q_y` should be " + \
            "`(m*T, p*T)` and `(m*T,)` respectively."
        )

    # Assert causality
    M = causality_mask_batch(m, p, T)
    if not np.all(U_y[~M] == 0):
        raise ValueError(
            "The controller is not causal. Found some non-zero matrix " +
            "U_{t, tau} with t < tau."
        )

    # System matrices
    H, L, C = system.batch_H, system.batch_L, system.batch_C
    B = system.batch_B

    # Initialize outputs
    U_eta, q_eta, S, s = None, None, None, None

    # Zero mean case
    ZERO_MEAN_CASE = np.all(q_y == 0) and np.all(init_model_state == 0)

    # Approach n°1: inverse matrix
    if approach == 1:
        S = np.linalg.inv(np.eye(p * T) - C @ H @ U_y)
        s = S @ (C @ H @ q_y + C @ L @ init_model_state)

        U_eta = U_y @ S
        q_eta = U_y @ s + q_y

    # Approach n°2: recursive computation
    elif approach == 2:
        C_t = system.C_t

        # Compute matrix S and vector s such that y = S @ eta + s
        S = np.eye(p*T) # (pT, pT)
        s = np.zeros((p*T,)) # (pT,)
        s[:p] = C_t(0) @ init_model_state # C_0 @ \hat x_0

        for t in range(1, T):
            # Fill out S and s rows related to y_t
            H_line = H[n*t:, :m*t][:n, :]
            HU = H_line @ U_y[:m*t, :p*t]
            S[p*t:, :p*t][:p, :] = C_t(t) @ HU @ S[:p*t, :p*t]

            s_ = HU @ s[:p*t] + H_line @ q_y[:m*t] + \
                    L[n*t:, :n*t][:n, :] @ init_model_state[:n*t]
            s[p*t:][:p] = C_t(t) @ s_

        U_eta = U_y @ S
        q_eta = U_y @ s + q_y

    # Approach n°3: solving linear system (SciPy)
    elif approach == 3:
        # Compute `H @ U` recursively (via `G @ B @ U = "AA" @ B @ U`)
        BU_ext = np.zeros((n*(T+1), p*(T+1)))  # (n(T+1), p(T+1))
        BU_ext[n:, p:] = B @ U_y
        HU = system.multiply_AA_X(BU_ext)[:, p:]
        I_CHU = np.eye(p*T) - C @ HU

        U_eta = sp.linalg.solve_triangular(I_CHU.T, U_y.T).T

    # Approach n°4: recursive computation with stable HU computation
    elif approach == 4:
        C_t = system.C_t

        # Compute matrix S and vector s such that y = S @ eta + s
        S = np.eye(p*T) # (pT, pT)
        s = np.zeros((p*T,)) # (pT,)
        s[:p] = C_t(0) @ init_model_state # C_0 @ \hat x_0

        BU_ext = np.zeros((n*(T+1), p*(T+1)))  # (n(T+1), p(T+1))
        BU_ext[n:, p:] = B @ U_y
        HU = system.multiply_AA_X(BU_ext)[:, p:]

        for t in range(1, T):
            # Fill out S and s rows related to y_t
            H_line = H[n*t:, :m*t][:n, :]
            HU_line = HU[n*t:, :p*t][:n, :]

            S[p*t:, :p*t][:p, :] = C_t(t) @ HU_line @ S[:p*t, :p*t]

            s_ = HU_line @ s[:p*t] + H_line @ q_y[:m*t] + \
                    L[n*t:, :n*t][:n, :] @ init_model_state[:n*t]
            s[p*t:][:p] = C_t(t) @ s_

        U_eta = U_y @ S
        q_eta = U_y @ s + q_y

    # Approach n°5: recursive stable computation
    elif approach == 5:
        B = system.batch_B
        X = np.zeros((n*(T+1), p*T)) # (n(T+1), pT)
        for i in range(T):
            BU_CX_I = B @ U_y @ (C @ X + np.eye(p*T)) # (nT, p*T)

            BU_CX_I_ext = np.zeros((n*(T+1), p*(T+1)))
            BU_CX_I_ext[n:, :-p] = BU_CX_I

            X_new = system.multiply_AA_X(BU_CX_I_ext)[:, :-p]# (n(T+1), p*T)
            X[n*(i+1):, :][:n, :] = X_new[n*(i+1):, :][:n, :]

        U_eta = U_y + U_y @ C @ X
        S = np.eye(p*T) + C @ X

    # Approach n°6: recursive stable computation with explicit recursion
    elif approach == 6:
        X = np.zeros((n*(T+1), p*T))
        CX_I = np.eye(p*T) # (pT, pT)
        for i in range(1,T+1):
            CX_I[p*(i-1):, :][:p, :] += \
                system.C_t(i-1) @ X[n*(i-1):, :][:n, :]
            X[n*i:, :][:n, :] = system.A_t(i-1) @ X[n*(i-1):, :][:n, :]
            X[n*i:, :][:n, :] += \
                system.B_t(i-1) @ U_y[m*(i-1):, :][:m, :] @ CX_I

        U_eta = U_y + U_y @ C @ X
        S = np.eye(p*T) + C @ X

    # Approach n°7: recursive stable computation with explicit recursion and
    #               broadcasting
    elif approach == 7:
        X = np.zeros((T+1, T, n, p)) # (T+1, T, n, p)
        CX_I = np.eye(p*T).reshape(T, p, T, p).swapaxes(1, 2) # (T, T, p, p)
        UU_y = U_y.reshape(T, m, T, p).swapaxes(1, 2) # (T, T, m, p)
        for i in range(1,T+1):
            CX_I[i-1, :] += system.C_t(i-1) @ X[i-1, :]
            U_CX_I = (UU_y[i-1, :, None] @ CX_I).sum(axis=0) # (T, m, p)
            X[i, :] = system.A_t(i-1) @ X[i-1, :]
            X[i, :] += system.B_t(i-1) @ U_CX_I

        X = X.swapaxes(1, 2).reshape((n*(T+1), p*T)) # (n(T+1), pT)
        U_eta = U_y + U_y @ C @ X
        S = np.eye(p*T) + C @ X

    else:
        raise NotImplementedError(
            f"The approach {approach} is not implemented for " + \
            "the computation of the purified outputs (U_eta, q_eta)."
        )

    if ZERO_MEAN_CASE:
        q_eta = np.zeros((m*T,)) # (mT,)
        s = np.zeros((p*T,)) # (pT,)

    if return_S_s:
        if S is None or s is None:
            raise NotImplementedError(
                f"The matrices `S` and `s` are not available with approach "
                f"{approach}."
            )
    if q_eta is None:
        raise NotImplementedError(
            "The vector `q_eta` is not available with approach " + \
            f"{approach}, unless `q_y` and `init_model_state` are zero."
        )

    # Force causality of the resulting controller due to numerical errors
    make_batch_U_causal(U_eta, T)

    if U_eta is None:
        raise RuntimeUnreachableError()

    if return_S_s:
        S = cast(NDArray, S)
        s = cast(NDArray, s)
        return (U_eta, q_eta, S, s)
    else:
        return (U_eta, q_eta)
