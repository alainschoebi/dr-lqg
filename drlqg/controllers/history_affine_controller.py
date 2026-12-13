from __future__ import annotations

# Typing
from typing import Literal, overload

# NumPy
import numpy as np
from numpy.typing import NDArray

# Python
from pathlib import Path

# SciPy
from scipy import sparse

# DR-LQG
from drlqg.distributions import Distribution, Normal
from drlqg.systems import LinearSystem, LTISystem, \
    LinearZeroMeanGaussianSystem, LTIZeroMeanGaussianSystem
from drlqg.controllers.controller import Controller
from drlqg.utils import causality_mask, causality_mask_batch, force_psd, \
    make_batch_U_causal
from drlqg.controllers.batch_Uq_purified_output import \
    compute_batch_Uq_purified_outputs_approaches

# Utils
from alutils import get_logger
from alutils.plotly import array_to_latex
logger = get_logger(__name__)

def vec(X: NDArray) -> NDArray:
    """ Vectorize a matrix X by stacking its column vectors. """
    return X.T.flatten()

class HistoryAffineController(Controller[NDArray, NDArray]):
    r"""
    Finite-horizon affine output-history controller.

    Control Law:
        At timestep t, the control input is an affine function of all
        observations available up to and including t:
            u_t = q_t + sum_{tau=0}^t U_{t, tau} y_tau.

        To ensure casuality of the controller, the gain matrices musy satisfy
            U_{t, tau} = 0, for all tau > t.

    Properties:
        U_t_tau: `NDArray(T, T, m, p)` control gain matrices at timestep `t`
                 applied to observation `y_tau`.
        q_t: `NDArray(T, m)` control offset vectors at timestep `t`.
        U: `NDArray(mT, pT)` batch control gain matrix.
        q: `NDArray(mT,)` batch control offset vector.
        m: `int` control input dimension.
        p: `int` observation dimension.
        T: `int` finite time horizon.
    """

    # Constructors
    def __init__(
            self,
            U_t_tau: NDArray,
            q_t: NDArray,
            *,
            make_read_only: bool = True
        ):
        """
        Construct a finite-horizon affine controller `HistoryAffineController`.

        Args:
            U_t_tau: `NDArray(T, T, m, p)` control gain matrices `U_{t, tau}`.
            q_t: `NDArray(T, m)` control offset vectors `q_t`.

        Optional Args:
            make_read_only: `bool` whether to make the provided arrays
                            read-only. If False, read-only copies are stored
                            instead. Default is True.

        Raises:
            ValueError: if the controller is not causal.
        """
        super().__init__(time_horizon=len(U_t_tau))

        self.__observations: list[NDArray] = []

        # Input arguments become read-only
        if make_read_only:
            U_t_tau.flags.writeable = False
            q_t.flags.writeable = False
        else:
            U_t_tau = U_t_tau.copy()
            q_t = q_t.copy()
            U_t_tau.flags.writeable = False
            q_t.flags.writeable = False

        # Store arguments
        self.__U_t_tau = U_t_tau
        self.__q_t = q_t
        self.__U_t_tau.flags.writeable = False
        self.__q_t.flags.writeable = False

        if not U_t_tau.ndim == 4 or not U_t_tau.shape[0] == U_t_tau.shape[1]:
            raise ValueError(
                "The argument `U_t_tau` must have dimensions `(T, T, m, p)`."
            )

        T, _, m, p = U_t_tau.shape
        if not q_t.shape == (T, m):
            raise ValueError(
                "The arguments `U_t_tau` and `q_t` must have dimensions " + \
                "`(T, T, m, p)` and `(T, m)` respectively."
            )

        # Compute batch representation
        self.__U = self.U_t_tau.swapaxes(1, 2).reshape(T*m, T*p)
        self.__q = self.q_t.flatten()
        self.__U.flags.writeable = False
        self.__q.flags.writeable = False

        # Assert that the controller is causal
        self._assert_causality()

    def _assert_causality(self) -> None:
        """
        Assert that the controller is causal. That is, verify that the matrices
        `U_{t, tau}` are zero for all `t < tau`.

        Raises:
            ValueError: if the controller is not causal.
        """
        m, p, T = self.m, self.p, self.T
        M = causality_mask(m, p, T) # (T, T, m, p)
        if not np.all(self.U_t_tau[~M] == 0):
            raise ValueError(
                "The controller is not causal. Found some non-zero matrix " +
                "U_{t, tau} with t < tau."
            )
        return None

    # Other constructors
    @staticmethod
    def from_batch_representation(
            U: NDArray,
            q: NDArray,
            T: int,
            *,
            make_read_only: bool = True,
        ) -> HistoryAffineController:
        """
        Construct a `HistoryAffineController` from batch matrices `U` and `q`.

        Args:
            U: `NDArray(mT, pT)` batch output-history gain matrix.
            q: `NDArray(mT,)` batch affine offset vector.
            T: `int` finite time horizon.

        Optional Args:
            make_read_only: `bool` whether to make the provided arrays
                            read-only. If False, read-only copies are stored
                            instead. Default is True.

        Returns:
            controller: `HistoryAffineController` represented by `U` and `q`.

        Raises:
            ValueError: if the dimensions of `U` and `q` are incompatible with
                        the time horizon or if `U` is not causal.
        """

        if not U.ndim == 2 or not q.ndim == 1:
            raise ValueError(
                "The dimensions of `U` and `q` should be `(m*T, p*T)` and " + \
                "`(m*T,)` respectively."
            )

        m, p = int(U.shape[0] / T), int(U.shape[1] / T)
        if not U.shape == (m*T, p*T) or not q.shape == (m*T,):
            raise ValueError(
                "The dimensions of `U` and `q` should be `(m*T, p*T)` and " + \
                "`(m*T,)` respectively."
            )

        # Input arguments become read-only
        if make_read_only:
            U.flags.writeable = False
            q.flags.writeable = False
        else:
            U = U.copy()
            q = q.copy()
            U.flags.writeable = False
            q.flags.writeable = False

        # Compute normal representation
        U_t_tau = U.reshape(T, m, T, p).swapaxes(1, 2)
        q_t = q.reshape(T, m)
        return HistoryAffineController(U_t_tau=U_t_tau, q_t=q_t)

    def export_npz(
            self,
            filename: str | Path,
        ) -> None:
        """
        Export the batch representation (U, q) of the controller as a `.npz`
        file. The file will contain the matrices `U` and `q` as well as the
        finite time horizon `T`.

        Args:
            filename: `str` or `Path` destination `.npz` file.
        """
        filename = Path(filename)
        if not filename.suffix == ".npz":
            raise ValueError("The output file must have a `.npz` extension.")
        np.savez(
            filename,
            U=self.U,
            q=self.q,
            T=self.T,
        )

    @staticmethod
    def from_npz(
            filename: str | Path,
        ) -> HistoryAffineController:
        """
        Import the batch representation (U, q) of the controller from a `.npz`
        file. The file must contain the matrices `U` and `q` as well as the
        finite time horizon `T`.

        Args:
            filename: `str` or `Path` source `.npz` file.

        Returns:
            controller: `HistoryAffineController` loaded from the file.
        """
        filename = Path(filename)
        if not filename.suffix == ".npz":
            raise ValueError("The input file must have a `.npz` extension.")
        if not filename.exists():
            raise FileNotFoundError(
                f"The input file `{filename}` does not exist."
            )
        data = np.load(filename)
        if "U" not in data or "q" not in data or "T" not in data:
            raise ValueError(
                "The input file must contain the matrices `U` and `q` " + \
                "as well as the finite time horizon `T`."
            )
        return HistoryAffineController.from_batch_representation(
            U=data["U"],
            q=data["q"],
            T=int(data["T"]),
        )

    @staticmethod
    def random(n: int | None, m:int, p: int, T: int,
               affine_term: bool = True) -> HistoryAffineController:
        """
        Construct a random `HistoryAffineController` with given dimensions.

        Args:
            n: `int` or `None` state dimension. This argument is unused.
            m: `int` control input dimension.
            p: `int` observation dimension.
            T: `int` finite time horizon.

        Optional Args:
            affine_term: `bool` whether to include an affine offset term `q_t`.
                         Default is True.

        Returns:
            `HistoryAffineController`: random affine controller.

        Note:
            The state dimension `n` is unused but accepted for compatibility
            with other system or controller constructors.
        """
        if np.isinf(T):
            raise ValueError("The time horizon `T` must be finite.")

        M = causality_mask(m, p, T) # (T, T, m, p)
        U_t_tau = np.random.randn(T, T, m, p) # (T, T, m, p)
        U_t_tau[~M] = 0 # make the controller causal
        q_t = np.random.randn(T, m) if affine_term else np.zeros((T, m))
        return HistoryAffineController(U_t_tau, q_t)

    def _control_input(self, observation: NDArray) -> NDArray:
        """
        Compute the control input from the observation history via the affine
        control law
            u_t = q_t + sum_{tau=0}^t U_{t, tau} y_tau.

        Args:
            observation: `NDArray(p,)` current observation `y_t`.

        Returns:
            control_input: `NDArray(m,)` computed control input `u_t`.
        """
        t = self.timestep

        self.__observations.append(observation)

        if t + 1 > len(self.U_t_tau):
            raise ValueError(
                f"The controller is only defined until timestep " + \
                f"{len(self.U_t_tau) - 1}."
            )

        y = np.array(self.__observations) # (t+1, p)
        Uy = (self.U_t_tau[t, :t+1, :, :] @ y[:, :, None])[..., 0] # (t+1, m, 1)
        Uy = np.sum(Uy, axis=0) # (m,)
        u = self.q_t[t] + Uy # (m,)
        return u

    def reset(self) -> None:
        """ Reset the timestep and clear the stored observation history. """
        super().reset()
        self.__observations = []

    @property
    def U_t_tau(self) -> NDArray:
        """
        `NDArray(T, T, m, p)`: Stacked control gain matrices `U_{t, tau}`.
        """
        return self.__U_t_tau

    @property
    def q_t(self) -> NDArray:
        """ `NDArray(T, m)`: Stacked control offset vectors `q_t`. """
        return self.__q_t

    @property
    def U(self) -> NDArray:
        """ `NDArray(mT, pT)`: Batch control gain matrix `U`. """
        return self.__U

    @property
    def q(self) -> NDArray:
        """ `NDArray(mT,)`: Batch control offset vector `q`. """
        return self.__q

    # Note: the `T` property is inherited from the `Controller` class.

    @property
    def m(self) -> int:
        """ `int`: Control input dimension of the controller. """
        return self.U_t_tau.shape[2]

    @property
    def p(self) -> int:
        """ `int`: Observation dimension of the controller. """
        return self.U_t_tau.shape[3]

    def latex(self, decimals: int = 2, max_dim: int = 3) -> str:
        """
        `str`: LaTeX representation of the controller.

        Optional Args:
            decimals: `int` number of decimal places to display. Default is 2.
            max_dim: `int` largest displayed array dimension. Larger
                     controllers are represented by their dimensions.
        """
        if self.U.shape == (1,1):
            return r"$\text{HistoryAffineController}\left(" + \
                   f"{self.U[0, 0]:.{decimals}f}, " + \
                   f"{self.q[0]:.{decimals}f}" + r"\right)$"

        if any(s > max_dim for s in (self.U.shape + self.q.shape)):
            return r"$\text{HistoryAffineController}\left(" + \
                   f"m={self.U_t_tau.shape[2]}, " + \
                   f"p={self.U_t_tau.shape[3]}, T={self.U_t_tau.shape[0]}" + \
                   r"\right)$"

        # Formatting with gray zeros to highlight causality
        m, p, T = self.m, self.p, self.T

        M = causality_mask_batch(m, p, T) # (T, T, m, p)

        # Note: the displayed U matrix is NOT the purified outputs U_eta!
        UU = np.char.mod("%.2f", self.U).astype(object) # (mT, pT)
        UU[~M] = r"\color{gray}{0}"

        # Join rows and columns for LaTeX representation
        U_text = r" \\ ".join([" & ".join(U_row) for U_row in UU])
        U_text = r"\begin{pmatrix} " + U_text + r" \end{pmatrix}"

        return r"$\text{HistoryAffineController}\left(" + \
               U_text + ", " + \
               array_to_latex(self.q, decimals=decimals)[1:-1] + r"\right)$"

    # Purified outputs
    def batch_Uq_purified_outputs(
            self,
            system: LinearSystem
        ) -> tuple[NDArray, NDArray]:
        r"""
        Compute batch matrices `U_eta` and `q_eta` such that
            u = U_eta @ eta + q_eta,
        where:
            u = (u_0, u_1, ..., u_{T-1}) in R^{mT},
            eta = (eta_0, eta_1, ..., eta_{T-1}) in R^{pT}.

        Args:
            system: `LinearSystem` the associated linear system.

        Returns:
            U_eta: `NDArray(mT, pT)` purified-output control gain
                   matrix U^(eta).
            q_eta: `NDArray(mT,)` purified-output control offset
                   vector q^(eta).

        Cache:
            If the `system._cache_ABCQR_key` is the same as the previous call,
            the function will return the cached values of `U_eta` and `q_eta`.
        """
        # Retrieve from cache if available
        # -> verify if the `system` dynamics and observation model are the same
        if hasattr(self, "_HistoryAffineController__U_eta_cache") and \
           hasattr(self, "_HistoryAffineController__q_eta_cache") and \
           hasattr(self, "_HistoryAffineController__U_q_eta_system_key") and \
           self.__U_q_eta_system_key == system._cache_ABCQR_key:
            return self.__U_eta_cache, self.__q_eta_cache

        U_eta, q_eta = self._compute_batch_Uq_purified_outputs(
                np.zeros(system.n), system
        )

        # Store in cache
        U_eta.flags.writeable, q_eta.flags.writeable = False, False
        self.__U_eta_cache, self.__q_eta_cache = U_eta, q_eta
        self.__U_q_eta_system_key = system._cache_ABCQR_key

        return U_eta, q_eta

    def batch_Uq_purified_outputs_with_init_model_state(
            self,
            system: LinearSystem,
            init_model_state: NDArray,
        ) -> tuple[NDArray, NDArray]:
        r"""
        Compute batch matrices `U_eta` and `q_eta` such that
            u = U_eta @ eta + q_eta,
        where:
            u = (u_0, u_1, ..., u_{T-1}) in R^{mT},
            eta = (eta_0, eta_1, ..., eta_{T-1}) in R^{pT}.

        Args:
            system: `LinearSystem` system.
            init_model_state: `NDArray(n,)` initial state of the model,
                              commonly denoted by \hat x_0.

        Returns:
            U_eta: `NDArray(mT, pT)` batch matrix.
            q_eta: `NDArray(mT,)` batch vector.

        Note:
            The `init_model_state` affects the transformed offset `q_eta`.
        """
        U_eta, q_eta = self._compute_batch_Uq_purified_outputs(
                init_model_state, system
        )
        return U_eta, q_eta

    @overload
    def _compute_batch_Uq_purified_outputs(
            self,
            init_model_state: NDArray,
            system: LinearSystem,
            *,
            return_S_s: Literal[False] = False,
            approach: Literal[-1, 1, 2, 3, 4, 5, 6, 7] = ...,
        ) -> tuple[NDArray, NDArray]:
        ...

    @overload
    def _compute_batch_Uq_purified_outputs(
            self,
            init_model_state: NDArray,
            system: LinearSystem,
            *,
            return_S_s: Literal[True],
            approach: Literal[-1, 1, 2, 3, 4, 5, 6, 7] = ...,
        ) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        ...

    def _compute_batch_Uq_purified_outputs(
            self,
            init_model_state: NDArray, system: LinearSystem,
            *,
            return_S_s: bool = False,
            approach: Literal[-1, 1, 2, 3, 4, 5, 6, 7] = -1,
        ) -> tuple[NDArray, NDArray] | \
             tuple[NDArray, NDArray, NDArray, NDArray]:
        r"""
        Compute batch matrices `U_eta` and `q_eta` such that
            u = U^eta @ eta + q^eta,
        where:
            u = (u_0, u_1, ..., u_{T-1}) in R^{mT},
            eta = (eta_0, eta_1, ..., eta_{T-1}) in R^{pT}.

        The matrix `S` and vector `s` are used in the transformation such that
            y = S @ eta + s,
        leading to the relation
            U^eta = U^y @ S,
            q^eta = q^y + U^y @ s.

        Args:
            init_model_state: `NDArray(n,)` initial state of the model,
                              commonly denoted by \hat x_0.
            system: `LinearSystem` associated linear system.

        Optional Args:
            return_S_s: `bool` whether to return the transformation matrix `S`
                        and offset `s`. Default is False.
            approach: `Literal[-1, 1, 2, 3, 4, 5, 6, 7]` transformation
                      implementation. `-1` selects the current implementation.
                      Default is `-1`.

        Returns:
            U_eta: `NDArray(mT, pT)` purified-output gain matrix.
            q_eta: `NDArray(mT,)` purified-output offset vector.

        Optional Returns:
            S: `NDArray(pT, pT)` observation transformation matrix, returned
               when `return_S_s` is True.
            s: `NDArray(pT,)` observation transformation offset, returned when
               `return_S_s` is True.

        Note:
            The `init_model_state` affects the transformed offset `q_eta`.
        """
        if not isinstance(system, LinearSystem):
            raise NotImplementedError(
                "The transformation (U_y, q_y) to (U_eta, q_eta) is only " + \
                "defined for systems of type `LinearSystem`."
            )
        n, m, p, T = system.dim

        if approach not in (-1, 1, 2, 3, 4, 5, 6, 7):
            raise ValueError(
                f"The approach {approach} is not supported for the " + \
                "computation of the purified outputs (U_eta, q_eta)."
            )

        if not approach == -1:
            return compute_batch_Uq_purified_outputs_approaches(
                self.U, self.q,
                init_model_state,
                system,
                return_S_s=return_S_s,
                approach=approach,
            )

        # Initialize outputs
        U_eta, q_eta, S, s = None, None, None, None

        # Zero mean case, i.e., q == 0 and \hat x_0 == 0.
        if np.all(self.q == 0) and np.all(init_model_state == 0):
            q_eta = np.zeros((m*T,)) # (mT,)
            s = np.zeros((p*T,)) # (pT,)

            HUC_I_LG = self.HUC_I_LG_matrix(system) # (n(T+1), n(T+1))
            HUC_I_G = HUC_I_LG[:, n:]  # (n(T+1), nT)

            B, C = system.batch_B, system.batch_C
            U_y = self.U
            S = np.eye(p*T) + C @ HUC_I_G @ B @ U_y # (pT, pT)
            U_eta = U_y @ S # (mT, pT)
            q_eta = np.zeros((m*T,)) # (mT,)
            s = np.zeros((p*T,)) # (pT,)

            # Force causality of the resulting controller due to numerical errors
            make_batch_U_causal(U_eta, T)

            if return_S_s:
                return (U_eta, q_eta, S, s)
            return (U_eta, q_eta)

        # Non-zero mean case
        # Note: the numerical stability is not guaranteed (TODO).
        return compute_batch_Uq_purified_outputs_approaches(
            self.U, self.q,
            init_model_state,
            system,
            return_S_s=return_S_s,
            approach=1,
        )


    @overload
    @staticmethod
    def _compute_batch_Uq_not_purified_outputs(
            U_eta: NDArray, q_eta: NDArray,
            init_model_state: NDArray, system: LinearSystem,
            *,
            return_S_s: Literal[False] = False,
        ) -> tuple[NDArray, NDArray]:
        ...

    @overload
    @staticmethod
    def _compute_batch_Uq_not_purified_outputs(
            U_eta: NDArray, q_eta: NDArray,
            init_model_state: NDArray, system: LinearSystem,
            *,
            return_S_s: Literal[True],
        ) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        ...

    @staticmethod
    def _compute_batch_Uq_not_purified_outputs(
            U_eta: NDArray, q_eta: NDArray,
            init_model_state: NDArray, system: LinearSystem,
            *,
            return_S_s: bool = False,
        ) -> tuple[NDArray, NDArray] | \
             tuple[NDArray, NDArray, NDArray, NDArray]:
        r"""
        Compute batch matrices `U` and `q` such that
            u = U @ y + q,
        using the purified representation matrices `U_eta`, `q_eta`.

        Args:
            U_eta: `NDArray(mT, pT)` purified-output gain matrix.
            q_eta: `NDArray(mT,)` purified-output offset vector.
            init_model_state: `NDArray(n,)` initial state of the model,
                              commonly denoted by \hat x_0.
            system: `LinearSystem` associated linear system.

        Optional Args:
            return_S_s: `bool` whether to return the transformation matrix `S`
                        and offset `s`. Default is False.

        Returns:
            U_y: `NDArray(mT, pT)` observation-history gain matrix.
            q_y: `NDArray(mT,)` observation-history offset vector.

        Optional Returns:
            S: `NDArray(pT, pT)` inverse observation transformation matrix,
               returned when `return_S_s` is True.
            s: `NDArray(pT,)` inverse observation transformation offset,
               returned when `return_S_s` is True.
        """
        if not isinstance(system, LinearSystem):
            raise NotImplementedError(
                "The transformation (U_eta, q_eta) to (U_y, q_y) is only " + \
                "defined for systems of type `LinearSystem`."
            )
        n, m, p, T = system.dim
        if not U_eta.shape == (m*T, p*T) or not q_eta.shape == (m*T,):
            raise ValueError(
                "The dimensions of `U_eta` and `q_eta` should be " + \
                "`(m*T, p*T)` and `(m*T,)` respectively."
            )

        # Assert causality
        M = causality_mask_batch(m, p, T)
        if not np.all(U_eta[~M] == 0):
            raise ValueError(
                "The controller is not causal. Found some non-zero matrix " +
                "U_{t, tau} with t < tau."
            )

        # System dimensions and matrices
        H, L, C = system.batch_H, system.batch_L, system.batch_C

        S = np.linalg.inv(np.eye(p * T) + C @ H @ U_eta)
        s = - S @ (C @ H @ q_eta + C @ L @ init_model_state)

        # Apply transformation
        U_y = U_eta @ S
        q_y = U_eta @ s + q_eta

        # Force causality of the resulting controller due to numerical errors
        make_batch_U_causal(U_y, T)

        return (U_y, q_y, S, s) if return_S_s else (U_y, q_y)

    # Purified outputs constructors
    @staticmethod
    def from_batch_Uq_purified_outputs(
            U_eta: NDArray,
            q_eta: NDArray,
            system: LinearSystem,
        ) -> HistoryAffineController:

        """
        Create a `HistoryAffineController` from the batch matrices `U_eta` and
        `q_eta` used in the purified outputs representation.

        Args:
            U_eta: `NDArray(mT, pT)` purified-output gain matrix.
            q_eta: `NDArray(mT,)` purified-output offset vector.
            system: `LinearSystem` associated linear system.

        Note:
            The conversion could be optimized by saving `U_eta` and `q_eta`
            instead of recomputing them. # TODO
        """
        if not U_eta.ndim == 2 or not q_eta.ndim == 1:
            raise ValueError(
                "The dimensions of `U_eta` and `q_eta` should be " + \
                "`(m*T, p*T)` and `(m*T,)` respectively."
            )

        n, m, p, T = system.dim
        if not U_eta.shape == (m*T, p*T) or not q_eta.shape == (m*T,):
            raise ValueError(
                "The dimensions of `U_eta` and `q_eta` should be " + \
                "`(m*T, p*T)` and `(m*T,)` respectively."
            )

        # Transform to NOT purified outputs representation
        U_y, q_y = \
            HistoryAffineController._compute_batch_Uq_not_purified_outputs(
                U_eta, q_eta, np.zeros(system.n), system
            )

        # Create the controller
        # Note: the constructor will verify the causality of the controller
        return HistoryAffineController.from_batch_representation(
            U_y, q_y, T, make_read_only=True
        )

    # Analytical expected costs
    def analytical_expected_cost(
            self,
            system: LinearSystem,
            init_state_distribution: Distribution | NDArray,
        ) -> float:
        """
        Compute the expected cost of a linear system with arbitrary disturbances
        using the analytical formula with batch matrices.

        Args:
            system: `LinearSystem` whose expected cost is evaluated.
            init_state_distribution: `Distribution` or `NDArray(n,)` initial
                                     state distribution or deterministic state.

        Returns:
            expected_cost: `float` expected finite-horizon cost.
        """
        if not isinstance(init_state_distribution,
                          (Distribution, np.ndarray)):
            raise ValueError(
                "The initial state distribution must be a `Distribution` " + \
                "or a NumPy array`."
            )

        if isinstance(init_state_distribution, Distribution) and \
           (init_state_distribution.scalar or \
            not init_state_distribution.dim == system.n):
            raise ValueError(
                "If the initial state distribution is a `Distribution`, it " +
                "must be a non-scalar `Distribution` of dimension `n`, where " +
                "`n` is the state dimension of the system."
            )

        # Handle NDArray as initial state distribution
        if isinstance(init_state_distribution, np.ndarray):
            init_state_distribution = Normal(
                init_state_distribution, np.zeros((system.n, system.n))
            )

        # Handle special system cases for efficiency (could be improved though)
        # Note: the order of if-elif statements is important due to subclasses
        if isinstance(system, LTIZeroMeanGaussianSystem):
            return self \
                ._analytical_expected_cost_for_lti_zero_mean_system(
                system, init_state_distribution
            )
        elif isinstance(system, LinearZeroMeanGaussianSystem):
            return self \
                ._analytical_expected_cost_for_linear_zero_mean_system(
                system, init_state_distribution
            )
        elif isinstance(system, LTISystem):
            return self._analytical_expected_cost_for_lti_system(
                system, init_state_distribution
            )
        elif isinstance(system, LinearSystem):
            return self._analytical_expected_cost_for_linear_system(
                system, init_state_distribution
            )
        else:
            raise NotImplementedError(
                "The analytical expected cost is only available for " +
                "systems of type `LinearSystem`."
            )

    def _analytical_expected_cost_N_n_matrices_non_robust(
            self,
            system: LinearSystem,
        ) -> tuple[tuple[NDArray, NDArray, NDArray],
                   tuple[NDArray, NDArray, NDArray],
                   tuple[NDArray, NDArray, NDArray],
                   float]:
        """
        Compute the `N_xx`, `N_vv`, `N_ww`, `N_xv`, `N_xw`, `N_vw` matrices and
        `n_x`, `n_v`, `n_w` vectors, and the constant `c` used in the expected
        cost of a linear system.

        Args:
            system: `LinearSystem` whose expected-cost coefficients are
                    computed.

        Returns:
            quadratic_terms: Tuple of matrices `(N_xx, N_vv, N_ww)` with shapes
                             `(n, n)`, `(nT, nT)`, and `(pT, pT)`.
            cross_terms: Tuple of matrices `(N_xv, N_xw, N_vw)` with shapes
                         `(n, nT)`, `(n, pT)`, and `(nT, pT)`.
            linear_terms: Tuple of vectors `(n_x, n_v, n_w)` with shapes `(n,)`,
                          `(nT,)`, and `(pT,)`.
            c: `float` constant cost term.
        """
        # Warning
        logger.warning(
            "The method `_analytical_expected_cost_N_n_matrices_non_robust` " +
            "is deprecated."
        )

        # System matrices
        L, G, H, B, C, Q, R = system.batch_LGHBCQR

        # Controller matrices to purified outputs representation
        U, q = self.batch_Uq_purified_outputs(system)

        # Compute useful matrices
        HU = H @ U
        HQH_R = H.T @ Q @ H + R
        HUC_I = HU @ C + np.eye(H.shape[0])
        HUC_I_L = HUC_I @ L
        HUC_I_G = HUC_I @ G
        UCL = U @ C @ L
        UCG = U @ C @ G

        # Compute matrix N_xx, N_vv, N_ww, N_xv, N_xw, N_vw
        N_xx = UCL.T @ R @ UCL + HUC_I_L.T @ Q @ HUC_I_L        # (n, n)
        N_vv = UCG.T @ R @ UCG + HUC_I_G.T @ Q @ HUC_I_G        # (nT, nT)
        N_ww = U.T @ HQH_R @ U                                  # (pT, pT)

        N_xv = UCL.T @ R @ UCG + HUC_I_L.T @ Q @ HUC_I_G        # (n, nT)
        N_xw = UCL.T @ HQH_R @ U + L.T @ Q @ HU                 # (n, pT)
        N_vw = UCG.T @ HQH_R @ U + G.T @ Q @ HU                 # (nT, pT)

        # Compute vectors n_x, n_v, n_w
        n_x = 2 * UCL.T @ HQH_R @ q + 2 * L.T @ Q @ H @ q       # (n,)
        n_v = 2 * UCG.T @ HQH_R @ q + 2 * G.T @ Q @ H @ q       # (nT,)
        n_w = 2 * U.T @ HQH_R @ q                               # (pT,)

        # Compute constant c
        c = float(q @ HQH_R @ q)                                # scalar

        # Force symmetry and positive semi-definiteness
        N_xx = force_psd(N_xx)
        N_vv = force_psd(N_vv)
        N_ww = force_psd(N_ww)

        return (N_xx, N_vv, N_ww), (N_xv, N_xw, N_vw), (n_x, n_v, n_w), c

    def _compute_HUC_I_LG_matrix(
            self,
            system: LinearSystem,
        ) -> NDArray:
        """
        Compute the matrix `X` given by
           `X = (H @ U^eta @ C + I) @ [L | G]`,
        which is computed via the equivalent expression
            `X = (I - G @ B @ U^y @ C)^{-1} @ [L | G]`.

        Args:
            system: `LinearSystem` for which the matrix is computed.

        Returns:
            X: `NDArray(n(T+1), n(T+1))` recursively computed matrix.
        """
        # Dimensions
        n, m, p, T = system.dim

        # System matrices
        B, C = system.batch_B, system.batch_C

        # Raw observations control gain matrix U^y
        U_y = self.U

        # Compute matrix X = (I - G @ B @ U^y @ C)^{-1} [L | G] recursively
        X = np.zeros((T+1, T+1, n, n)) # (T+1, T+1, n, n)
        X[0, 0] = np.eye(n)

        B_ext = np.zeros((n*(T+1), m*T)) # (n(T+1), mT)
        B_ext[n:, :] = B # stack B below a row of zeros
        BUC = B_ext @ U_y @ C # (n(T+1), n(T+1))
        BUC = BUC.reshape(T+1, n, T+1, n).swapaxes(1, 2) # (T+1, T+1, n, n)

        for i in range(1,T+1):
            BUCW_I_line = (BUC[i, :, None] @ X).sum(axis=0) # (T+1, n, n)
            BUCW_I_line[i] += np.eye(n)

            X[i, :] = system.A_t(i-1) @ X[i-1, :]
            X[i, :] += BUCW_I_line

        X = X.swapaxes(1, 2).reshape((n*(T+1), n*(T+1))) # (n(T+1), n(T+1))
        return X

    def HUC_I_LG_matrix(
            self,
            system: LinearSystem,
        ) -> NDArray:
        """
        Compute the matrix `X` given by
           `X = (H @ U^eta @ C + I) @ [L | G]`,
        which is computed via the equivalent expression
            `X = (I - G @ B @ U^y @ C)^{-1} @ [L | G]`.

        Args:
            system: `LinearSystem` associated linear system.

        Returns:
            HUC_I_LG: `NDArray(n(T+1), n(T+1))` matrix, i.e., the matrix
                      `X = (H @ U^eta @ C + I) @ [L | G]`.

        Cache:
            The resulting matrix is stored in cached and reused for systems with
            the same dynamics and observation model.
        """
        # Retrieve from cache if available
        if hasattr(self, "_HistoryAffineController__HUC_I_LG_matrix_cache") and\
           hasattr(self, "_HistoryAffineController__HUC_I_LG_system_key") and \
           self.__HUC_I_LG_system_key == system._cache_ABCQR_key:
            return self.__HUC_I_LG_matrix_cache

        # Compute the matrix X = (H @ U^eta @ C + I) @ [L | G]
        X = self._compute_HUC_I_LG_matrix(system)
        X.flags.writeable = False  # Make it read-only

        # Store in cache
        self.__HUC_I_LG_matrix_cache = X
        self.__HUC_I_LG_system_key = system._cache_ABCQR_key

        return X

    def analytical_expected_cost_useful_matrices(
            self,
            system: LinearSystem,
        ) -> tuple[tuple[NDArray, NDArray, NDArray],
                   tuple[NDArray, NDArray, NDArray]]:
        """
        Compute the useful matrices used in the analytical expected cost of a
        linear system. In particular, the matrices
            - `U^eta @ C @ L`
            - `U^eta @ C @ G`
            - `U^eta`
            and,
            - `(H @ U^eta @ C + I) @ L`
            - `(H @ U^eta @ C + I) @ G`
            - `H @ U^eta`
        are computed using a recursively and numerically stable method given
        that the controller is "stabilizing" the system.

        Args:
            system: `LinearSystem` for which the matrices are computed.

        Returns:
            A tuple of matrices that can be broken down into:
                UCL: `NDArray(mT, n)`, the `U^eta @ C @ L` matrix,
                UCG: `NDArray(mT, nT)`, the `U^eta @ C @ G` matrix,
                U_eta: `NDArray(mT, pT)` purified output control gain matrix `U^eta`,
                HUC_I_L: `NDArray(n(T+1), n)`, the `(H @ U^eta @ C + I) @ L`
                         matrix,
                HUC_I_G: `NDArray(n(T+1), nT)`, the `(H @ U^eta @ C + I) @ G`
                         matrix,
                HU: `NDArray(n(T+1), pT)`, the `H @ U^eta` matrix.
        """
        # Dimensions
        n, m, p, T = system.dim

        # System matrices
        B, C = system.batch_B, system.batch_C

        # Raw observations control gain matrix U^y
        U_y = self.U

        # Compute the matrix X = (H @ U^eta @ C + I) @ [L | G]
        X = self.HUC_I_LG_matrix(system)  # (n(T+1), n(T+1))

        # Compute the following matrices using X:
        #   (H @ U^eta @ C + I) @ L = (I - G @ B @ U^y @ C)^{-1} @ L
        #   (H @ U^eta @ C + I) @ G = (I - G @ B @ U^y @ C)^{-1} @ G
        #   H @ U^eta               = (I - G @ B @ U^y @ C)^{-1} @ G @ B @ U
        HUC_I_L = X[:, :n]  # (n(T+1), n)
        HUC_I_G = X[:, n:]  # (n(T+1), nT)
        HU = HUC_I_G @ B @ U_y # (n(T+1), pT)

        # Compute purified-output control gain matrix U^eta
        U_eta = U_y @ (np.eye(p*T) + C @ HUC_I_G @ B @ U_y)

        # Compute `U^eta @ C @ [L | G]`
        U_yC = U_y @ C  # (mT, n(T+1))
        UCL = U_yC @ HUC_I_L # (mT, n)
        UCG = U_yC @ HUC_I_G # (mT, nT)

        if any(np.abs(x).max() > 1e100
               for x in (UCL, UCG, U_eta, HUC_I_L, HUC_I_G, HU)):
            raise ValueError(
                "Numerical instability detected in expected cost matrices."
            )

        return (UCL, UCG, U_eta), (HUC_I_L, HUC_I_G, HU)

    def expected_cost_P_matrices(
            self,
            system: LinearSystem,
        ) -> tuple[NDArray, NDArray, NDArray]:
        """
        Compute the `P_x`, `P_v`, `P_w` matrices used in the expected cost of a
        linear system.

        Args:
            system: `LinearSystem` whose cost matrices are computed.

        Returns:
            P_x: `NDArray(n, n)` initial-state covariance cost matrix.
            P_v: `NDArray(nT, nT)` process-noise covariance cost matrix.
            P_w: `NDArray(pT, pT)` observation-noise covariance cost matrix.
        """
        # Useful matrices
        (UCL, UCG, U_eta), (HUC_I_L, HUC_I_G, HU) = \
            self.analytical_expected_cost_useful_matrices(system)

        # Cost matrices
        Q, R = system.batch_Q, system.batch_R

        # Compute P_x, P_v, P_w matrices
        P_x =   UCL.T @ R @ UCL + HUC_I_L.T @ Q @ HUC_I_L  # (n, n)
        P_v =   UCG.T @ R @ UCG + HUC_I_G.T @ Q @ HUC_I_G  # (nT, nT)
        P_w = U_eta.T @ R @ U_eta +    HU.T @ Q @ HU       # (pT, pT)

        return P_x, P_v, P_w

    def expected_cost_P_stationary_matrices(
            self,
            system: LinearSystem,
        ) -> tuple[NDArray, NDArray, NDArray]:
        """
        Compute the `P_x`, `P_v`, `P_w` matrices used in the expected cost of a
        linear system for stationary disturbances.

        Args:
            system: `LinearSystem` whose stationary cost matrices are
                    computed.

        Returns:
            P_x: `NDArray(n, n)` initial-state covariance cost matrix.
            P_v: `NDArray(n, n)` stationary process-noise covariance cost
                 matrix.
            P_w: `NDArray(p, p)` stationary observation-noise covariance cost
                 matrix.
        """
        # Dimensions
        n, m, p, T = system.dim

        # Compute nonstationary P_x, P_v, P_w matrices
        P_x, P_v, P_w = self.expected_cost_P_matrices(system)

        # Compute stationary matrices
        PP_x = P_x

        P_v = P_v.reshape(T, n, T, n).swapaxes(1, 2) # (T, T, n, n)
        PP_v = P_v[np.diag_indices(T)].sum(axis=0)

        P_w = P_w.reshape(T, p, T, p).swapaxes(1, 2) # (T, T, p, p)
        PP_w = P_w[np.diag_indices(T)].sum(axis=0)

        return PP_x, PP_v, PP_w

    def _analytical_expected_cost_N_n_matrices(
            self,
            system: LinearSystem,
        ) -> tuple[tuple[NDArray, NDArray, NDArray],
                   tuple[NDArray, NDArray, NDArray],
                   tuple[NDArray, NDArray, NDArray],
                   float]:
        """
        Compute the `N_xx`, `N_vv`, `N_ww`, `N_xv`, `N_xw`, `N_vw` matrices and
        `n_x`, `n_v`, `n_w` vectors, and the constant `c` used in the expected
        cost of a linear system.

        Args:
            system: `LinearSystem` whose expected-cost coefficients are
                    computed.

        Returns:
            quadratic_terms: Tuple `(N_xx, N_vv, N_ww)` with shapes `(n, n)`,
                             `(nT, nT)`, and `(pT, pT)`.
            cross_terms: Tuple `(N_xv, N_xw, N_vw)` with shapes `(n, nT)`,
                         `(n, pT)`, and `(nT, pT)`.
            linear_terms: Tuple `(n_x, n_v, n_w)` with shapes `(n,)`, `(nT,)`,
                          and `(pT,)`.
            c: `float` constant cost term.
        """
        # Useful matrices
        (UCL, UCG, U_eta), (HUC_I_L, HUC_I_G, HU) = \
            self.analytical_expected_cost_useful_matrices(system)

        # Cost matrices
        Q, R = system.batch_Q, system.batch_R

        # Compute matrices N_xx, N_vv, N_ww
        N_xx =   UCL.T @ R @ UCL + HUC_I_L.T @ Q @ HUC_I_L  # (n, n)
        N_vv =   UCG.T @ R @ UCG + HUC_I_G.T @ Q @ HUC_I_G  # (nT, nT)
        N_ww = U_eta.T @ R @ U_eta +    HU.T @ Q @ HU       # (pT, pT)

        # Compute cross-term matrices N_xv, N_xw, N_vw
        N_xv = UCL.T @ R @ UCG +   HUC_I_L.T @ Q @ HUC_I_G  # (n, nT)
        N_xw = UCL.T @ R @ U_eta + HUC_I_L.T @ Q @ HU       # (n, pT)
        N_vw = UCG.T @ R @ U_eta + HUC_I_G.T @ Q @ HU       # (nT, pT)

        # Compute vectors n_x, n_v, n_w
        # Note: the approach below is not yet recursive and hence likely not
        #       numerically stable. However, the components below are zero
        #       for the zero mean case.
        n_x = np.zeros((system.n,))  # (n,)
        n_v = np.zeros((system.n * system.T,))  # (nT,)
        n_w = np.zeros((system.p * system.T,))  # (pT,)
        c = 0. # scalar
        if not np.all(self.q == 0):
            _, q_eta = self.batch_Uq_purified_outputs(system)
            H, q = system.batch_H, q_eta
            Hq = H @ q_eta # (n(T+1),)
            n_x =   2 * UCL.T @ R @ q + 2 * HUC_I_L.T @ Q @ Hq  # (n,)
            n_v =   2 * UCG.T @ R @ q + 2 * HUC_I_G.T @ Q @ Hq  # (nT,)
            n_w = 2 * U_eta.T @ R @ q      + 2 * HU.T @ Q @ Hq  # (pT,)

            # Compute constant c
            c = float(q_eta @ R @ q_eta + Hq @ Q @ Hq) # scalar

        # Force symmetry and positive semi-definiteness
        N_xx, N_vv, N_ww = force_psd(N_xx), force_psd(N_vv), force_psd(N_ww)

        return (N_xx, N_vv, N_ww), (N_xv, N_xw, N_vw), (n_x, n_v, n_w), c

    def _analytical_expected_cost_P_N_n_stationary_matrices(
            self,
            system: LinearSystem,
        ) -> tuple[tuple[NDArray, NDArray, NDArray],
                   tuple[NDArray, NDArray, NDArray],
                   tuple[NDArray, NDArray, NDArray],
                   tuple[NDArray, NDArray, NDArray],
                   float]:
        """
        Compute the `P_x`, `P_v`, `P_w` matrices and `N_xx`, `N_vv`, `N_ww`,
        `N_xv`, `N_xw`, `N_vw` matrices and `n_x`, `n_v`, `n_w` vectors, and the
        constant `c` used in the expected cost of a linear system.

        Args:
            system: `LinearSystem` whose expected-cost coefficients are
                    computed.

        Returns
            (P_x, P_v, P_w): tuple of `NDArray` matrices `(n, n)`, `(n, n)`,
                             `(p, p)`.
            (N_xx, N_vv, N_ww): tuple of `NDArray` matrices `(n, n)`, `(n, n)`,
                                `(p, p)`.
            (N_xv, N_xw, N_vw): tuple of `NDArray` matrices `(n, n)`, `(n, p)`,
                                `(n, p)`.
            (n_x, n_v, n_w): tuple of `NDArray` vectors `(n,)`, `(n,)`, `(p,)`.
            c: `float` constant.
        """
        # Get nonstationary matrices
        (N_xx, N_vv, N_ww), (N_xv, N_xw, N_vw), (n_x, n_v, n_w), c = \
            self._analytical_expected_cost_N_n_matrices(system)

        # Dimensions
        n, m, p, T = system.dim

        # Compute stationary matrices P_x, P_v, P_w and N_xx, N_vv, N_ww
        P_x = N_xx

        N_vv = N_vv.reshape(T, n, T, n).swapaxes(1, 2) # (T, T, n, n)
        P_v = N_vv[np.diag_indices(T)].sum(axis=0)           # (p, p)
        N_vv = np.sum(N_vv, axis=(0, 1))                     # (n, n)

        N_ww = N_ww.reshape(T, p, T, p).swapaxes(1, 2) # (T, T, p, p)
        P_w = N_ww[np.diag_indices(T)].sum(axis=0)           # (p, p)
        N_ww = np.sum(N_ww, axis=(0, 1))                     # (p, p)

        N_xv = N_xv.reshape(n, T, n).swapaxes(0, 1)       # (T, n, n)
        N_xv = N_xv.sum(axis=0)                              # (n, n)

        N_xw = N_xw.reshape(n, T, p).swapaxes(0, 1)       # (T, n, p)
        N_xw = N_xw.sum(axis=0)                              # (n, p)

        N_vw = N_vw.reshape(T, n, T, p).swapaxes(1, 2) # (T, T, n, p)
        N_vw = N_vw.sum(axis=(0, 1))                         # (n, p)

        n_x = n_x                                              # (n,)
        n_v = n_v.reshape(T, n).sum(axis=0)                    # (n,)
        n_w = n_w.reshape(T, p).sum(axis=0)                    # (p,)

        return (
            (P_x, P_v, P_w),
            (N_xx, N_vv, N_ww),
            (N_xv, N_xw, N_vw),
            (n_x, n_v, n_w),
            c
        )

    def _analytical_expected_cost_block_P_N_n_matrices(
            self,
            system: LinearSystem,
        ) -> tuple[tuple[NDArray, NDArray, NDArray], NDArray, NDArray, float]:
        """
        Computes the matrices `P_x`, `P_v` and `P_w`, the block matrix `N`,
        the block vector `n`, and the constant `c` used in the expected cost of
        a linear system.

        Args:
            system: `LinearSystem` whose expected-cost coefficients are
                    computed.

        Returns:
            (P_x, P_v, P_w): tuple of `NDArray` matrices `(n, n)`, `(nT, nT)`,
                             `(pT, pT)`.
            N: `NDArray(n + nT + pT, n + nT + pT)` block matrix.
            n: `NDArray(n + nT + pT,)` block vector.
            c: `float` constant.
        """
        (N_xx, N_vv, N_ww), (N_xv, N_xw, N_vw), (n_x, n_v, n_w), c = \
            self._analytical_expected_cost_N_n_matrices(system)

        N = np.asarray(np.block([[N_xx,     N_xv, N_xw],
                                 [N_xv.T,   N_vv, N_vw],
                                 [N_xw.T, N_vw.T, N_ww]]))

        n = np.concatenate([n_x, n_v, n_w])
        return (N_xx, N_vv, N_ww), N, n, c

    def _analytical_expected_cost_block_P_N_n_stationary_matrices(
            self,
            system: LinearSystem,
        ) -> tuple[tuple[NDArray, NDArray, NDArray], NDArray, NDArray, float]:
        """
        Computes the matrices `P_x`, `P_v` and `P_w`, the block matrix `N`,
        the block vector `n`, and the constant `c` used in the expected cost of
        a linear system for stationary disturbances.

        Args:
            system: `LinearSystem` whose expected-cost coefficients are
                    computed.

        Returns
            (P_x, P_v, P_w): tuple of `NDArray` matrices `(n, n)`, `(n, n)`,
                             `(p, p)`.
            N: `NDArray(2n + p, 2n + p)` block matrix.
            n: `NDArray(2n + p,)` block vector.
            c: `float` constant.
        """
        (P_x, P_v, P_w), (N_xx, N_vv, N_ww), (N_xv, N_xw, N_vw), \
        (n_x, n_v, n_w), c = \
            self._analytical_expected_cost_P_N_n_stationary_matrices(system)

        N = np.asarray(np.block([[N_xx,     N_xv, N_xw],
                                 [N_xv.T,   N_vv, N_vw],
                                 [N_xw.T, N_vw.T, N_ww]])) # (2n + p, 2n + p)

        n = np.concatenate([n_x, n_v, n_w]) # (2n + p,)
        return (P_x, P_v, P_w), N, n, c

    def _analytical_expected_cost_for_linear_system(
            self,
            system: LinearSystem,
            init_state_distribution: Distribution,
        ) -> float:
        """
        Compute the finite-horizon expected cost of a general linear system
        under this `HistoryAffineController`.

        Args:
            system: `LinearSystem` whose expected cost is evaluated.
            init_state_distribution: `Distribution` initial-state distribution.

        Returns:
            expected_cost: `float` expected cost.
        """

        (P_x, P_v, P_w), N, n, c = \
            self._analytical_expected_cost_block_P_N_n_matrices(system)

        # Initial state distribution and model
        loc_x = init_state_distribution.mean
        cov_x = init_state_distribution.cov

        # Disturbances means and covariances
        v_t_mean = system.v_t_mean_array() # (T, n)
        w_t_mean = system.w_t_mean_array() # (T, p)
        loc_v = v_t_mean.flatten() # (nT,)
        loc_w = w_t_mean.flatten() # (pT,)
        v_t_cov = system.v_t_cov_array() # (T, n, n)
        w_t_cov = system.w_t_cov_array() # (T, p, p)
        cov_v = sparse.block_diag(v_t_cov) # (nT, nT)
        cov_w = sparse.block_diag(w_t_cov) # (pT, pT)

        # Combined mean vector
        loc_xvw = np.concatenate((loc_x, loc_v, loc_w)) # (n + nT + pT,)

        # Compute the expected cost
        cost = np.trace(P_x @ cov_x) + \
               np.trace(P_v @ cov_v) + \
               np.trace(P_w @ cov_w)
        cost += float(loc_xvw @ N @ loc_xvw) + np.dot(n, loc_xvw) + c

        return cost

    def _analytical_expected_cost_for_linear_zero_mean_system(
            self,
            system: LinearZeroMeanGaussianSystem,
            init_state_distribution: Distribution,
        ) -> float:
        """
        Compute the finite-horizon expected cost of a linear system subject to
        zero-mean Gaussian noise under this `HistoryAffineController`.

        Args:
            system: `LinearZeroMeanGaussianSystem` whose expected cost is
                    evaluated.
            init_state_distribution: `Distribution` initial-state distribution.

        Returns:
            expected_cost: `float` expected cost.
        """

        (N_xx, N_vv, N_ww), (N_xv, N_xw, N_vw), (n_x, n_v, n_w), c = \
            self._analytical_expected_cost_N_n_matrices(system)

        # Initial state distribution and model
        loc_x = init_state_distribution.mean
        cov_x = init_state_distribution.cov

        # Disturbances covariances
        v_t_cov = system.v_t_cov_array() # (T, n, n)
        w_t_cov = system.w_t_cov_array() # (T, p, p)
        cov_v = sparse.block_diag(v_t_cov) # (nT, nT)
        cov_w = sparse.block_diag(w_t_cov) # (pT, pT)

        # Compute the expected cost
        cost = np.trace(N_xx @ cov_x) + \
               np.trace(N_vv @ cov_v) + \
               np.trace(N_ww @ cov_w)
        cost += float(loc_x @ N_xx @ loc_x) + np.dot(n_x, loc_x) + c
        return cost

    def _analytical_expected_cost_for_lti_system(
            self,
            system: LTISystem,
            init_state_distribution: Distribution,
        ) -> float:
        """
        Compute the finite-horizon expected cost of an LTI system under this
        `HistoryAffineController`.

        Args:
            system: `LTISystem` whose expected cost is evaluated.
            init_state_distribution: `Distribution` initial-state distribution.

        Returns:
            expected_cost: `float` expected cost.
        """

        (P_x, P_v, P_w), N, n, c = \
            self._analytical_expected_cost_block_P_N_n_stationary_matrices(
                system
            )

        # Initial state distribution and model
        loc_x = init_state_distribution.mean
        cov_x = init_state_distribution.cov

        # Disturbances means and covariances
        loc_v = system.v.mean # (n,)
        loc_w = system.w.mean # (p,)
        cov_v = system.v.cov # (n, n)
        cov_w = system.w.cov # (p, p)

        # Combined mean vector
        loc_xvw = np.concatenate((loc_x, loc_v, loc_w)) # (2n + p,)

        # Compute the expected cost
        cost = np.trace(P_x @ cov_x) + \
               np.trace(P_v @ cov_v) + \
               np.trace(P_w @ cov_w)
        cost += float(loc_xvw @ N @ loc_xvw) + np.dot(n, loc_xvw) + c

        return cost

    def _analytical_expected_cost_for_lti_zero_mean_system(
            self,
            system: LTIZeroMeanGaussianSystem,
            init_state_distribution: Distribution[np.ndarray],
        ) -> float:
        """
        Compute the finite-horizon expected cost of an LTI system subjec to
        zero-mean Gaussian noise under this `HistoryAffineController`.

        Args:
            system: `LTIZeroMeanGaussianSystem` whose expected cost is
                    evaluated.
            init_state_distribution: `Distribution` initial-state distribution.

        Returns:
            expected_cost: `float` expected cost.
        """

        (P_x, P_v, P_w), (N_xx, N_vv, N_ww), (N_xv, N_xw, N_vw), \
        (n_x, n_v, n_w), c = \
            self._analytical_expected_cost_P_N_n_stationary_matrices(system)

        # Initial state distribution and model
        loc_x = init_state_distribution.mean
        cov_x = init_state_distribution.cov

        # Disturbances covariances
        cov_v = system.v.cov # (n, n)
        cov_w = system.w.cov # (p, p)

        # Compute the expected cost
        cost = np.trace(P_x @ cov_x) + \
               np.trace(P_v @ cov_v) + \
               np.trace(P_w @ cov_w)
        cost += float(loc_x @ N_xx @ loc_x) + np.dot(n_x, loc_x) + c

        return cost

    @staticmethod
    def analytical_expected_cost_N_n_matrices_for_U_q_vectorization(
            system: LinearSystem,
            init_state_distribution: Distribution[np.ndarray],
        ) -> tuple[NDArray, NDArray, float]:
        r"""
        Compute the matrix `N`, the vector `n`, and the constant `c`, used in
        the expected cost of a linear system when vectorizing the control gain
        matrix `U` with the offset `q`.

        The expected cost is computed as:
            J = vecUq^T N vecUq + n^T vecUq + c
        where vecUq = [vec(U), q]^T is the vectorized control gain matrix
        `U` concatenated with the offset `q`.

        Args:
            system: `LinearSystem` whose cost is constructed.
            init_state_distribution: `Distribution` initial-state distribution.

        Returns:
            N: `NDArray(mTpT + mT, mTpT + mT)` quadratic cost matrix.
            n: `NDArray(mTpT + mT,)` linear cost vector.
            c: `float` constant cost term.
        """
        # System matrices
        _, m, p, T = system.dim
        L, G, H, B, C, Q, R = system.batch_LGHBCQR

        # Compute useful matrices
        HQ = H.T @ Q
        R_HQH = HQ @ H + R

        # Initial state distribution and model
        loc_x = init_state_distribution.mean
        cov_x = init_state_distribution.cov

        # Disturbances means and covariances
        v_t_mean = system.v_t_mean_array() # (T, n)
        w_t_mean = system.w_t_mean_array() # (T, p)
        loc_v = v_t_mean.flatten() # (nT,)
        loc_w = w_t_mean.flatten() # (pT,)
        v_t_cov = system.v_t_cov_array() # (T, n, n)
        w_t_cov = system.w_t_cov_array() # (T, p, p)
        cov_v = sparse.block_diag(v_t_cov) # (nT, nT)
        cov_w = sparse.block_diag(w_t_cov) # (pT, pT)

        # Useful vectors
        e = L @ loc_x + G @ loc_v                   # (n(T+1),)
        f = C @ e + loc_w                               # (pT,)

        E = L @ cov_x @ L.T + G @ cov_v @ G.T #(n(T+1), n(T+1))
        F = C @ E @ C.T + cov_w                      # (pT, pT)

        f1 = np.append(f, 1)                          # (pT+1,)
        F00 = np.pad(F, ((0, 1), (0, 1)))        # (pT+1, pT+1)

        # Compute the N, n, c matrices
        N = np.kron(np.outer(f1, f1) + F00, R_HQH)    # (vUq, vUq)
                                           # with vUq = mT*pT + mT

        n = 2 * np.kron(f1, HQ @ e)                       # (vUq,)
        n[:-m*T] += 2 * vec(HQ @ E @ C.T)

        c = np.trace(Q @ E) + e @ Q @ e                   # scalar

        return N, n, c

    def analytical_expected_cost_via_U_q_vectorization(
            self,
            system: LinearSystem,
            init_state_distribution: Distribution[np.ndarray],
        ) -> float | tuple[float, tuple[NDArray, NDArray, float]]:
        """
        Compute the expected cost of a linear system with arbitrary disturbances
        using the analytical formula with vectorized control gain matrix `U` and
        offset vector `q`.

        Args:
            system: `LinearSystem` whose expected cost is evaluated.
            init_state_distribution: `Distribution` initial-state distribution.

        Returns:
            expected_cost: `float` expected cost.
        """
        # Compute the N, n, c matrices for the expected cost
        N, n, c = HistoryAffineController \
            .analytical_expected_cost_N_n_matrices_for_U_q_vectorization(
                system, init_state_distribution
            )

        # Controller matrices to purified outputs representation
        U, q = self.batch_Uq_purified_outputs(system)

        # Vectorize U and q
        vecU = vec(U) # (mT*pT,)
        vecUq = np.concatenate((vecU, q)) # (mT*pT + pT,)

        # Compute cost
        cost = vecUq @ N @ vecUq + np.dot(n, vecUq) + c
        return cost

    @overload
    @staticmethod
    def optimal_for(
            system: LinearSystem,
            init_state_distribution: Distribution[np.ndarray],
            *,
            return_cost: Literal[False] = False,
        ) -> HistoryAffineController: ...

    @overload
    @staticmethod
    def optimal_for(
            system: LinearSystem,
            init_state_distribution: Distribution[np.ndarray],
            *,
            return_cost: Literal[True],
        ) -> tuple[HistoryAffineController, float]: ...

    @staticmethod
    def optimal_for(
            system: LinearSystem,
            init_state_distribution: Distribution[np.ndarray],
            *,
            return_cost: bool = False,
        ) -> HistoryAffineController | tuple[HistoryAffineController, float]:
        """
        Given a `LinearSystem` and any initial state `Distribution`, compute an
        optimal `HistoryAffineController` among all the affine policies.

        Args:
            system: `LinearSystem` for which the optimal controller is sought.
            init_state_distribution: `Distribution` initial-state distribution.

        Optional Args:
            return_cost: `bool` whether to also return the optimal expected
                         cost. Default is False.

        Returns:
            controller: Optimal affine `HistoryAffineController`.

        Optional Returns:
            expected_cost: `float` optimal expected cost, returned when
                           `return_cost` is True.
        """
        N, n, c = HistoryAffineController \
            .analytical_expected_cost_N_n_matrices_for_U_q_vectorization(
                system, init_state_distribution
            )

        # Apply causality mask to N and n
        _, m, p, T = system.dim
        M = causality_mask_batch(m, p, T)
        vecM_with_q = np.full(m*T*p*T + m*T, fill_value=True, dtype=bool)
        vecM_with_q[:-m*T] = vec(M)
        N_causal = N[vecM_with_q, :][:, vecM_with_q] # (vCausal, vCausal)
        n_causal = n[vecM_with_q]                            # (vCausal,)

        # Compute the optimal vectorized U and q
        vecUq_causal = np.linalg.lstsq(N_causal, -n_causal/2)[0] # (vCausal,)

        # Reconstruct U and q from the vectorized representation
        vecUq = np.zeros(m*T*p*T + m*T,)
        vecUq[vecM_with_q] = vecUq_causal
        U = vecUq[:-m*T].reshape(p*T, m*T).T  # (mT, pT)
        q = vecUq[-m*T:]  # (mT,)

        # Create the controller from the purified-output batch representation
        controller = HistoryAffineController.from_batch_Uq_purified_outputs(
            U, q, system
        )

        # Compute the expected cost of the optimal controller
        if return_cost:
            cost = vecUq @ N @ vecUq + np.dot(n, vecUq) + c
            return controller, cost

        return controller
