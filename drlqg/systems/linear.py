from __future__ import annotations

# Typing
from typing import Callable, Optional, cast, Sequence

# NumPy
import numpy as np
from numpy.typing import NDArray

# Python
import uuid

# SciPy
from scipy import sparse

# DR-LQG
from drlqg import Timestep, TimeHorizon, InfiniteTimeHorizon, Matrix
from drlqg.distributions import Distribution, Dirac
from drlqg.disturbances import Disturbance, DisturbancesXVW
from drlqg.systems.system import System
from drlqg.utils import time_bounded, finite_horizon_only, \
    product_accumulation_matrix, no_inheritance_classmethod, causality_mask

# Utils
from alutils import Number, get_logger, RuntimeUnreachableError
logger = get_logger(__name__)

SPMatrix = sparse.csr_matrix

class LinearSystem(System[NDArray, NDArray, NDArray, NDArray]):
    """
    Linear time-varying system with arbitrary disturbances.

    State Dynamics:
        The state x_t evolves according to the linear dynamics
            x_{t+1} = A_t x_t + B_t u_t + v_t.

    Observation Model:
        The observation y_t is generated according to the linear model
            y_t = C_t x_t + w_t.

    Costs:
        The stage cost are g_t = x_t' Q_t x_t + u_t' R_t u_t.
        The terminal cost is g_T = x_T' P x_T.
        The total cost hence equals sum_{t=0}^{T-1} g_t + g_T.

    Properties:
        A_t: `(n,n)` state transition matrices at timestep `t`.
        B_t: `(n,m)` control matrices at timestep `t`.
        C_t: `(p,n)` observation matrices at timestep `t`.
        Q_t: `(n,n)` state cost matrices at timestep `t`.
        P: `(n,n)` terminal cost matrix.
        R_t: `(m,m)` control cost matrices at timestep `t`.
        v_t: `(n,)` process noise distribution at timestep `t`.
        w_t: `(p,)` observation noise distribution at timestep `t`.
    """

    # Constructors
    def __init__(
            self,
            A_t: Callable[[Timestep], Matrix],
            B_t: Callable[[Timestep], Matrix],
            C_t: Callable[[Timestep], Matrix],
            Q_t: Callable[[Timestep], Matrix],
            P: Matrix | None,
            R_t: Callable[[Timestep], Matrix],
            v_t: Callable[[Timestep], Distribution],
            w_t: Callable[[Timestep], Distribution],
            time_horizon: TimeHorizon = InfiniteTimeHorizon,
        ):
        """
        Constructor for the `LinearSystem` class.

        Args:
            A_t: `(n,n)` state transition matrices at timestep `t`.
            B_t: `(n,m)` control matrices at timestep `t`.
            C_t: `(p,n)` observation matrices at timestep `t`.
            Q_t: `(n,n)` state cost matrices at timestep `t`.
            P: `(n,n)` or `None` terminal cost matrix.
            R_t: `(m,m)` control cost matrices at timestep `t`.
            v_t: `(n,)` process noise distribution at timestep `t`.
            w_t: `(p,)` observation noise distribution at timestep `t`.

        Optional Args:
            time_horizon: `(int)` or `np.inf` time horizon of the system.
                          Default is infinite horizon, i.e., `np.inf`.

        Examples:
            >>> A_t = lambda t: 6 * t
            >>> A_t = lambda t: np.array([[1, t, t**2], [2, 2, 3]])
        """

        # Handle terminal cost matrix P
        if P is not None and np.isinf(time_horizon):
            raise ValueError(
                "Terminal cost matrix `P` was provided but the time horizon is "
                "infinite."
            )
        if P is None and not np.isinf(time_horizon):
            raise ValueError(
                "Terminal cost matrix `P` is `None` but the time horizon is "
                "finite."
            )

        # Save attributes
        self.__A_t, self.__B_t, self.__C_t = A_t, B_t, C_t # type: ignore
        self.__Q_t, self.__P, self.__R_t = Q_t, P, R_t     # type: ignore
        self.__v_t, self.__w_t = v_t, w_t

        # Scalars to NDArrays automatic conversion if necessary
        if isinstance(A_t(0), Number):
            self.__A_t = lambda t: np.array([[A_t(t)]])
        if isinstance(B_t(0), Number):
            self.__B_t = lambda t: np.array([[B_t(t)]])
        if isinstance(C_t(0), Number):
            self.__C_t = lambda t: np.array([[C_t(t)]])
        if isinstance(Q_t(0), Number):
            self.__Q_t = lambda t: np.array([[Q_t(t)]])
        if P is not None and isinstance(P, Number):
            self.__P = np.array([[P]])
        if isinstance(R_t(0), Number):
            self.__R_t = lambda t: np.array([[R_t(t)]])

        # Type hints
        self.__A_t: Callable[[Timestep], NDArray]
        self.__B_t: Callable[[Timestep], NDArray]
        self.__C_t: Callable[[Timestep], NDArray]
        self.__Q_t: Callable[[Timestep], NDArray]
        self.__P: NDArray | None
        self.__R_t: Callable[[Timestep], NDArray]

        # Scalar distribution to NDArrays conversion if necessary
        if v_t(0).scalar:
            self.__v_t = lambda t: v_t(t).to_ndarray_distribution()

        if w_t(0).scalar:
            self.__w_t = lambda t: w_t(t).to_ndarray_distribution()

        # Initialize System
        System.__init__(self, time_horizon=time_horizon)

        # Shape assertions
        if not self.A_t(0).shape == (self.n, self.n):
            raise ValueError("A_t must have shape (n,n).")
        if not self.B_t(0).shape == (self.n, self.m):
            raise ValueError("B_t must have shape (n,m).")
        if not self.C_t(0).shape == (self.p, self.n):
            raise ValueError("C_t must have shape (p,n).")
        if not self.Q_t(0).shape == (self.n, self.n):
            raise ValueError("Q_t must have shape (n,n).")
        if self.__P is not None and not self.P.shape == (self.n, self.n):
            raise ValueError("P must have shape (n,n).")
        if not self.R_t(0).shape == (self.m, self.m):
            raise ValueError("R_t must have shape (m,m).")
        if not self.v_t(0).dim == self.n:
            raise ValueError("v_t must have dimension n.")
        if not self.w_t(0).dim == self.p:
            raise ValueError("w_t must have dimension p.")

        # Initialize cache
        self._clear_cache()

    @classmethod
    @no_inheritance_classmethod
    def from_lists(
        cls,
        A_t: Sequence[Matrix],
        B_t: Sequence[Matrix],
        C_t: Sequence[Matrix],
        Q_t: Sequence[Matrix],
        P: Optional[Matrix],
        R_t: Sequence[Matrix],
        v_t: Sequence[Distribution],
        w_t: Sequence[Distribution],
        time_horizon: int,
    ) -> LinearSystem:
        """
        Linear system constructor from list of matrices and distributions.

        Args:
            A_t: list of `(n,n)` state transition matrices.
            B_t: list of `(n,m)` control matrices.
            C_t: list of `(p,n)` observation matrices.
            Q_t: list of `(n,n)` state cost matrices.
            P: `(n,n)` terminal cost matrix.
            R_t: list of `(m,m)` control cost matrices.
            v_t: list of `(n,)` process noise distributions.
            w_t: list of `(p,)` observation noise distributions.
            time_horizon: positive integer or `np.inf`.

        Examples:
            >>> A_t = [1, 2, 3]
            >>> A_t = [np.eye(3) * t for t in range(7)]
        """
        # Verify lengths
        for x in [A_t, B_t, C_t, Q_t, R_t, v_t, w_t]:
            if not len(x) == time_horizon:
                raise ValueError(
                    f"All input sequences must have equal length matching the "
                    f"provided time horizon ({time_horizon})."
                )

        # Convert to lambda functions
        A_t_lambda = lambda t: A_t[t]
        B_t_lambda = lambda t: B_t[t]
        C_t_lambda = lambda t: C_t[t]
        Q_t_lambda = lambda t: Q_t[t]
        R_t_lambda = lambda t: R_t[t]
        v_t_lambda = lambda t: v_t[t]
        w_t_lambda = lambda t: w_t[t]

        # Create system
        return LinearSystem(
            A_t=A_t_lambda, B_t=B_t_lambda, C_t=C_t_lambda,
            Q_t=Q_t_lambda, P=P, R_t=R_t_lambda,
            v_t=v_t_lambda, w_t=w_t_lambda,
            time_horizon=time_horizon
        )

    @property
    def state_type(self) -> type:
        return np.ndarray

    def set_state(self, state) -> None:
        if isinstance(state, Number):
            state = np.array([state])
        if state is not None and \
           (not isinstance(state, np.ndarray) or not state.shape == (self.n,)):
            raise ValueError(
                f"The `state` must either be a NumPy array of shape (n,) " + \
                f"with n={self.n}, or `None`. If n=1, it can also be a " + \
                f"scalar."
            )
        super().set_state(state)

    def _disturbance(self, control_input: NDArray) -> NDArray:
        t = self.timestep
        v_t = self.v_t(t).sample()
        return cast(np.ndarray, v_t)

    def _dynamics(self, control_input: NDArray, disturbance: NDArray) -> NDArray:

        # Verify dimensions
        if isinstance(control_input, Number):
            logger.warning(
                "The control input being a scalar is deprecated. "
                "Use a NumPy array instead."
            )
            control_input = np.array([control_input])
        if not isinstance(control_input, np.ndarray) or \
           not control_input.ndim == 1 or not len(control_input) == self.m:
            raise ValueError(
                "The `control_input` must be a 1D NumPy array of shape " +
                "`(m,)`. When m=1, it can also be a scalar."
            )
        if not isinstance(disturbance, np.ndarray) or \
           not disturbance.ndim == 1 or not len(disturbance) == self.n:
            raise ValueError(
                "The `disturbance` must be a 1D NumPy array of shape `(n,)`."
            )

        # Dynamics
        t = self.timestep
        return self.A_t(t) @ self.state + \
               self.B_t(t) @ control_input + \
               disturbance

    def _stage_cost(self, control_input: NDArray, disturbance: NDArray) -> float:
        t = self.timestep
        if isinstance(control_input, Number):
            control_input = np.array([control_input])
        return float(self.state @ self.Q_t(t) @ self.state + \
                     control_input @ self.R_t(t) @ control_input)

    def _terminal_cost(self) -> float:
        if self.P is None:
            raise ValueError("Terminal cost matrix P was not provided.")
        return float(self.state @ self.P @ self.state)

    def _observe(self) -> NDArray:
        t = self.timestep
        w_t = self.w_t(t).sample()
        return self.C_t(t) @ self.state + w_t

    @finite_horizon_only
    def verify_disturbances_dimensions(
            self,
            disturbances_xvw: DisturbancesXVW
        ) -> None:
        """
        Verify that the disturbances dimensions match those of the system.

        Raises:
            ValueError: if the dimensions do not match.
        """
        n, m, p, T = self.dim
        if not isinstance(disturbances_xvw, DisturbancesXVW):
            raise TypeError(
                "The `disturbances_xvw` must be an instance of " +
                "`DisturbancesXVW`."
            )
        if not disturbances_xvw.x.dim == n or \
           not all(disturbances_xvw.v_t(t).dim == n for t in range(T)) or \
           not all(disturbances_xvw.w_t(t).dim == p for t in range(T)):
            raise ValueError(
                f"The dimension of the disturbances does not match the " +
                f"dimension of the system, i.e.:"
                f"  - x: {n} vs. {disturbances_xvw.x.dim},\n"
                f"  - v_t: {n} vs. {disturbances_xvw.v_t(0).dim},\n"
                f"  - w_t: {p} vs. {disturbances_xvw.w_t(0).dim}.\n"
            )
        return None

    # General Properties
    @time_bounded("T-1")
    def A_t(self, t: Timestep) -> NDArray:
        """ `NDArray(n,n)`: State transition matrix `A_t` at timestep `t`. """
        return self.__A_t(t)

    @time_bounded("T-1")
    def B_t(self, t: Timestep) -> NDArray:
        """ `NDArray(n,m)`: Control matrix `B_t` at timestep `t`. """
        return self.__B_t(t)

    @time_bounded("T-1")
    def C_t(self, t: Timestep) -> NDArray:
        """ `NDArray(p,n)`: Observation matrix `C_t` at timestep `t`. """
        return self.__C_t(t)

    @time_bounded("T-1")
    def Q_t(self, t: Timestep) -> NDArray:
        """ `NDArray(n,n)`: State cost matrix `Q_t` at timestep `t`. """
        return self.__Q_t(t)

    @property
    @finite_horizon_only
    def P(self) -> NDArray:
        """ `NDArray(n,n)`: Terminal cost matrix `P`. """
        if self.__P is None: raise RuntimeUnreachableError()
        return self.__P

    @time_bounded("T-1")
    def R_t(self, t: Timestep) -> NDArray:
        """ `NDArray(m,m)`: Control cost matrix `R_t` at timestep `t`. """
        return self.__R_t(t)

    @time_bounded("T-1")
    def v_t(self, t: Timestep) -> Distribution[np.ndarray]:
        """
        `Distribution[NDArray(n,)]`: Process noise distribution `v_t` at
        timestep `t`.
        """
        return self.__v_t(t)

    @time_bounded("T-1")
    def w_t(self, t: Timestep) -> Distribution[np.ndarray]:
        """
        `Distribution[NDArray(p,)]`: Observation noise distribution `w_t` at
        timestep `t`.
        """
        return self.__w_t(t)

    @time_bounded("T-1")
    def v_t_mean(self, t: Timestep) -> NDArray:
        """
        `NDArray(n,)`: Process noise mean vector `v_t_mean` at timestep `t`.
        """
        return cast(np.ndarray, self.v_t(t).mean)

    @time_bounded("T-1")
    def w_t_mean(self, t: Timestep) -> NDArray:
        """
        `NDArray(p,)`: Observation noise mean vector `w_t_mean` at timestep `t`.
        """
        return cast(np.ndarray, self.w_t(t).mean)

    @time_bounded("T-1")
    def v_t_cov(self, t: Timestep) -> NDArray:
        """
        `NDArray(n,n)`: Process noise covariance matrix `v_t_cov` at timestep
        `t`.
        """
        return cast(np.ndarray, self.v_t(t).cov)

    @time_bounded("T-1")
    def w_t_cov(self, t: Timestep) -> NDArray:
        """
        `NDArray(p,p)`: Observation noise covariance matrix `w_t_cov` at
        timestep `t`.
        """
        return cast(np.ndarray, self.w_t(t).cov)

    # Array properties (only for finite horizon)
    @finite_horizon_only
    def A_t_array(self) -> NDArray:
        """
        `NDArray`(nT, nT)`: Batch matrix of the state transition matrices `A_t`.
        """
        return np.array([self.__A_t(t) for t in range(self.T)])

    @finite_horizon_only
    def B_t_array(self) -> NDArray:
        """
        `NDArray`(nT, mT)`: Batch matrix of the control matrices `B_t`.
        """
        return np.array([self.__B_t(t) for t in range(self.T)])

    @finite_horizon_only
    def C_t_array(self) -> NDArray:
        """
        `NDArray`(pT, nT)`: Batch matrix of the observation matrices `C_t`.
        """
        return np.array([self.__C_t(t) for t in range(self.T)])

    @finite_horizon_only
    def Q_t_array(self) -> NDArray:
        """
        `NDArray`(nT, nT)`: Batch matrix of the cost matrices `Q_t`.
        """
        return np.array([self.__Q_t(t) for t in range(self.T)])

    @finite_horizon_only
    def Q_t_array_with_P(self) -> NDArray:
        """
        `NDArray`(n(T+1), n(T+1)`: Batch matrix of the cost matrices `Q_t`
        including `P`.
        """
        return np.concat([self.Q_t_array(), [self.P]], axis=0)

    @finite_horizon_only
    def R_t_array(self) -> NDArray:
        """ `NDArray`(mT, mT)`: Batch matrix of the cost matrices `R_t`. """
        return np.array([self.__R_t(t) for t in range(self.T)])

    @finite_horizon_only
    def v_t_mean_array(self) -> NDArray:
        """
        `NDArray`(T, n)`: Process noise mean vectors `v_t_mean`.
        """
        return np.array([self.v_t_mean(t) for t in range(self.T)])

    @finite_horizon_only
    def w_t_mean_array(self) -> NDArray:
        """
        `NDArray`(T, p)`: Observation noise mean vectors `w_t_mean`.
        """
        return np.array([self.w_t_mean(t) for t in range(self.T)])

    @finite_horizon_only
    def v_t_cov_array(self) -> NDArray:
        """
        `NDArray`(T, n, n)`: Process noise covariance matrices `v_t_cov`.
        """
        return np.array([self.v_t_cov(t) for t in range(self.T)])

    @finite_horizon_only
    def w_t_cov_array(self) -> NDArray:
        """
        `NDArray`(T, p, p)`: Observation noise covariance matrices `w_t_cov`.
        """
        return np.array([self.w_t_cov(t) for t in range(self.T)])

    # Dimension properties
    @property
    def n(self) -> int:
        """ `int`: Dimension of the state vector. """
        return self.A_t(0).shape[0]

    @property
    def m(self) -> int:
        """ `int`: Dimension of the control input vector. """
        return self.B_t(0).shape[1]

    @property
    def p(self) -> int:
        """ `int`: Dimension of the observation vector. """
        return self.C_t(0).shape[0]

    @property
    def dim(self) -> tuple[int, int, int, int]:
        """
        Dimensions `(n, m, p, T)` of the system.

        Raises:
            ValueError: if the system is infinite horizon since `T` is not
                        defined.
        """
        return self.n, self.m, self.p, self.T

    # Positive definitess checks
    def R_t_appear_positive_definite(self) -> bool:
        """
        `bool`: Whether or not the control cost matrices `R_t` "appear" to be
        positive definite.

        Note:
            This is only an approximate test as it does not verify the positive
            definiteness of `R_t` for all timesteps `t`.
        """
        if self.time_horizon < 10:
            return bool(np.all(np.linalg.det(self.R_t_array()) > 1e-20))
        else:
            T = self.T if self.is_finite_horizon else 100
            for _ in range(10):
                t = int(np.random.randint(0, T))
                if np.linalg.det(self.R_t(t)) < 1e-20:
                    return False
        return True

    def w_t_cov_appear_positive_definite(self) -> bool:
        """
        `bool`: Whether or not the observation noise covariance matrices
        `w_t_cov` "appear" to be positive definite.

        Note:
            This is only an approximate test as it does not verify the positive
            definiteness of `w_t_cov` for all timesteps `t`.
        """
        if self.time_horizon < 10:
            return bool(np.all(np.linalg.det(self.w_t_cov_array()) > 1e-20))
        else:
            T = self.T if self.is_finite_horizon else 100
            for _ in range(10):
                t = int(np.random.randint(0, T))
                if np.linalg.det(self.w_t_cov(t)) < 1e-20:
                    return False
        return True

    # Representations
    def __repr__(self):
        return self.__str__()

    def __str__(self):
        state = None
        try: state = self.state
        except: pass
        return f"{self.__class__.__name__} at timestep {self.timestep} " + \
               f"with:\n" + \
               f"  - dimensions n: {self.n}, m: {self.m}, p: {self.p} \n" + \
               f"  - time horizon T: {self.time_horizon}\n" + \
               f"  - accumulated cost: {self.accumulated_cost:.4g}\n" + \
               f"  - state x: {state}\n"

    # Cache
    def _copy_cache_from(self, other: LinearSystem) -> None:
        """
        Copy the cache of the batch matrices from another system.

        Args:
            other: `LinearSystem` to copy the cache from.
        """
        # Copy cache
        self.__LGH = other.__LGH
        self.__LGH_sp = other.__LGH_sp
        self.__BCQR = other.__BCQR
        self.__BCQR_sp = other.__BCQR_sp

        # Copy cache key
        self.__cache_ABCQR_key = other.__cache_ABCQR_key

    def _clear_cache(self) -> None:
        """
        Clear the cache of the batch matrices.
        """
        # Initialize batch matrices HGLD / BCQR to None
        self.__LGH: tuple[NDArray, NDArray, NDArray] | None = None
        self.__LGH_sp: tuple[SPMatrix, SPMatrix, SPMatrix] | None = None
        self.__BCQR: tuple[NDArray, NDArray, NDArray, NDArray] | None = None
        self.__BCQR_sp: tuple[SPMatrix, SPMatrix, SPMatrix, SPMatrix] | None = \
            None

        # Reset the cache key
        self.__cache_ABCQR_key: str = uuid.uuid4().hex

    @property
    @finite_horizon_only
    def _cache_ABCQR_key(self) -> str:
        """
        `str` key to identify the cache of the batch matrices. In particular,
        if two keys are matching, it means that the system dynamics `A_t`,
        `B_t`, the observation model `C_t`, and the cost matrices `Q_t`, `P`,
        `R_t` are the same.

        Note:
            The disturbances `v_t` and `w_t` are not considered in the key
            since they do not affect the batch matrices. Hence, the disturbances
            might differ, but the batch matrices will still be the same.
        """
        return self.__cache_ABCQR_key

    # Other constructors
    @classmethod
    @no_inheritance_classmethod
    def copy_with_disturbances(
        cls,
        system: LinearSystem,
        v_t: Disturbance,
        w_t: Disturbance,
    ) -> LinearSystem:
        """
        Create a new system with the same dynamics and cost as another system.

        The benefit of this function is that the batch matrices `H`, `G`, `L`,
        `C`, `D`, `Q`, `R` are not recomputed since they are independent from
        the disturbances `v_t` and `w_t`.

        Args:
            system: `LinearSystem` to copy.
            v_t: `Disturbance` the new process noise distributions.
            w_t: `Disturbance` the new measurement noise distributions.

        Returns:
            new_system: `LinearSystem` with the same dynamics and cost but with
                        the provided disturbances.
        """
        if not isinstance(system, LinearSystem):
            raise TypeError(
                "The system must be a LinearSystem."
            )

        P = system.P if system.is_finite_horizon else None
        new_system = LinearSystem(
            A_t=system.A_t, B_t=system.B_t, C_t=system.C_t,
            Q_t=system.Q_t, P=P, R_t=system.R_t,
            v_t=v_t, w_t=w_t,
            time_horizon=system.time_horizon,
        )

        # Copy cache if it exists
        new_system._copy_cache_from(system)
        return new_system

    # Batch representation
    @property
    @finite_horizon_only
    def batch_BCQR(self) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        """
        Batch matrices `(B, C, Q, R)` used in the batch representation.

        Returns:
            B: `NDArray(nT, mT)` control matrix.
            C: `NDArray(pT, n(T+1))` observation matrix.
            Q: `NDArray(n(T+1), n(T+1))` cost matrix.
            R: `NDArray(mT, mT)` cost matrix.
        """
        if self.__BCQR is None:
            self._compute_batch_BCQR()
        if self.__BCQR is None:
            raise RuntimeUnreachableError()
        return self.__BCQR

    @property
    @finite_horizon_only
    def batch_BCQR_sp(self) \
        -> tuple[SPMatrix, SPMatrix, SPMatrix, SPMatrix]:
        """
        Batch matrices `(B, C, Q, R)` used in the batch representation.

        Returns:
            B `SPMatrix(nT, mT)` control matrix.
            C `SPMatrix(pT, n(T+1))` observation matrix.
            Q `SPMatrix(n(T+1), n(T+1))` cost matrix.
            R `SPMatrix(mT, mT)` cost matrix.
        """
        if self.__BCQR_sp is None:
            self._compute_batch_BCQR()
        if self.__BCQR_sp is None:
            raise RuntimeUnreachableError()
        return self.__BCQR_sp

    @finite_horizon_only
    def _compute_batch_BCQR(self) -> None:
        """
        Compute batch matrices `(B, C, Q, R)` used in the batch representation.
        """

        # Verify that the matrices have not been computed yet
        if self.__BCQR is not None:
            raise ValueError(
                "The batch matrices `(B, C, Q, R)` have already been computed. "
                "Use the property `batch_BCQR` to access them."
            )

        # Dimensions
        n, m, p, T = self.dim

        B = sparse.block_diag(
            [self.B_t(t) for t in range(T)]
        ).tocsr() # (nT, mT)

        C = sparse.block_diag(
            [self.C_t(t) for t in range(T)] + [np.zeros((p, n))]
        ).tocsr()[:-p, :] # (pT, n(T+1))
        #).tocsr()[:p*(T-1), :] # (pT, n(T+1))

        Q = sparse.block_diag(
            [self.Q_t(t) for t in range(T)] + [self.P]
        ).tocsr() # (n(T+1), n(T+1))

        R = sparse.block_diag(
            [self.R_t(t) for t in range(T)]
        ).tocsr() # (mT, mT)

        # Cache the sparse result
        if not isinstance(B, SPMatrix) or \
           not isinstance(C, SPMatrix) or \
           not isinstance(Q, SPMatrix) or \
           not isinstance(R, SPMatrix):
            raise RuntimeUnreachableError(
                "The batch matrices (B, C, Q, R) must be of type SPMatrix."
            )
        self.__BCQR_sp = (B, C, Q, R)

        # Convert to dense arrays
        B = B.toarray() # (nT, mT)
        C = C.toarray() # (pT, n(T+1))
        Q = Q.toarray() # (n(T+1), n(T+1))
        R = R.toarray() # (mT, mT)

        # Cache the dense result
        for x in [B, C, Q, R]:
            if not isinstance(x, np.ndarray):
                raise RuntimeUnreachableError()
            x.flags.writeable = False
        self.__BCQR = (B, C, Q, R)

        return None

    @property
    @finite_horizon_only
    def batch_LGH(self) -> tuple[NDArray, NDArray, NDArray]:
        r"""
        Batch matrices `(L, G, H)` used in the batch representation.

        The method returns matrices `L`, `G`, `H` such that:
            x = H @ u + G @ v + L @ x_0 (dynamics)
        where:
            H = G @ B,
            x = (x_0, x_1, ..., x_T) in R^{n(T+1)},
            u = (u_0, ..., u_{T-1}) in R^{mT},
            v = (v_0, ..., v_{T-1}) in R^{nT},
            with x_0 the system initial state in R^n.

        Returns:
            L: `NDArray(n(T+1), n)` dynamics matrix.
            G: `NDArray(n(T+1), nT)` dynamics matrix.
            H: `NDArray(n(T+1), mT)` dynamics matrix.
        """
        if self.__LGH is None:
            self._compute_batch_LGH()
        if self.__LGH is None:
            raise RuntimeUnreachableError()
        return self.__LGH

    @property
    @finite_horizon_only
    def batch_LGH_sp(self) -> tuple[SPMatrix, SPMatrix, SPMatrix]:
        r"""
        Batch matrices `(L, G, H)` used in the batch representation.

        The method returns matrices `L`, `G`, `H` such that:
            x = H @ u + G @ v + L @ x_0 (dynamics)
        where:
            H = G @ B,
            x = (x_0, x_1, ..., x_T) in R^{n(T+1)},
            u = (u_0, ..., u_{T-1}) in R^{mT},
            v = (v_0, ..., v_{T-1}) in R^{nT},
            with x_0 the system initial state in R^n.

        Returns:
            L: `SPMatrix(n(T+1), n)` dynamics matrix.
            G: `SPMatrix(n(T+1), nT)` dynamics matrix.
            H: `SPMatrix(n(T+1), mT)` dynamics matrix.
        """
        if self.__LGH_sp is None:
            self._compute_batch_LGH()
        if self.__LGH_sp is None:
            raise RuntimeUnreachableError()
        return self.__LGH_sp

    # Batch representation
    @property
    @finite_horizon_only
    def batch_LGHBCQR(self) -> tuple[NDArray, NDArray, NDArray,
                                     NDArray, NDArray, NDArray, NDArray]:
        r"""
        Batch matrices `(L, G, H, B, C, Q, R)` used in the batch representation.

        The method returns matrices `L`, `G`, `H`, `B`, `C`, `Q`, `R` such that:
            x = H @ u + G @ v + L @ x_0 (dynamics)
            y = C @ x + w (observations)
            eta = D @ v + w + L @ (x_0 - \hat x_0) (purified observations)
            J = x^T @ Q @ x + u^T @ R @ u (cost)
        where:
            D = C @ G,
            H = G @ B,
            x = (x_0, x_1, ..., x_T) in R^{n(T+1)},
            u = (u_0, ..., u_{T-1}) in R^{mT},
            v = (v_0, ..., v_{T-1}) in R^{nT},
            w = (w_0, ..., w_{T-1}) in R^{pT},
            eta = (eta_0, ..., eta_{T-1}) in R^{pT}.,
            with x_0 the system initial state in R^n, and
                 \hat x_0 the model initial state in R^n.

        Returns:
            L: `NDArray(n(T+1), n)` dynamics matrix.
            G: `NDArray(n(T+1), nT)` dynamics matrix.
            H: `NDArray(n(T+1), mT)` dynamics matrix.
            B: `NDArray(nT, mT)` control matrix.
            C: `NDArray(pT, n(T+1))` observation matrix.
            Q: `NDArray(n(T+1), n(T+1))` cost matrix.
            R: `NDArray(mT, mT)` cost matrix.
        """
        return self.batch_LGH + self.batch_BCQR

    @finite_horizon_only
    def _compute_batch_LGH(self) -> None:
        """
        Compute batch matrices `(L, G, H)` used in the batch representation.
        """
        # Verify that the matrices have not been computed yet
        if self.__LGH is not None:
            raise ValueError(
                "The batch matrices `(L, G, H)` have already been computed. "
                "Use the property `batch_LGH` to access them."
            )

        # Dimensions
        n, m, p, T = self.dim

        # Build product accumulation matrix AA as
        # [               I              0      ...     0]
        # [             A_0              I   0    ...   0]
        # [         A_1*A_0            A_1   I   0  ... 0]
        # :                                             :
        # [A_{T-1}*...*A_0 A_{T-1}*...*A_1      ...     I]
        AA_sp = SPMatrix(
            product_accumulation_matrix(self.A_t, T)
        ) # (n(T+1), n(T+1))
        B_sp = self.batch_B_sp # (nT, mT)

        # Decompose AA into AA = [L, G] and compute H as H = G @ B
        L_sp = cast(SPMatrix, AA_sp[:, :n]) # (n(T+1), n)
        G_sp = cast(SPMatrix, AA_sp[:, n:]) # (n(T+1), nT)
        H_sp = cast(SPMatrix, G_sp @ B_sp) # (n(T+1), mT)

        # Verify type
        for x in [H_sp, G_sp, L_sp]:
            if not isinstance(x, SPMatrix):
                raise RuntimeUnreachableError()

        # Convert to dense arrays
        G = G_sp.toarray() # (n(T+1), nT)
        L = L_sp.toarray() # (n(T+1), n)
        H = H_sp.toarray() # (n(T+1), mT)

        # Cache the result
        for x in [L, G, H]:
            if not isinstance(x, np.ndarray):
                raise RuntimeUnreachableError()
            x.flags.writeable = False
        self.__LGH = (L, G, H)
        self.__LGH_sp = (L_sp, G_sp, H_sp)
        return None

    @property
    @finite_horizon_only
    def batch_L(self) -> NDArray:
        """ `NDArray(n(T+1), n)`: Batch dynamics matrix. """
        return self.batch_LGH[0]

    @property
    @finite_horizon_only
    def batch_L_sp(self) -> SPMatrix:
        """ `SPMatrix(n(T+1), n)`: Batch dynamics matrix. """
        return self.batch_LGH_sp[0]

    @property
    @finite_horizon_only
    def batch_G(self) -> NDArray:
        """ `NDArray(n(T+1), nT)`: Batch dynamics matrix. """
        return self.batch_LGH[1]

    @property
    @finite_horizon_only
    def batch_G_sp(self) -> SPMatrix:
        """ `SPMatrix(n(T+1), nT)`: Batch dynamics matrix. """
        return self.batch_LGH_sp[1]

    @property
    @finite_horizon_only
    def batch_H(self) -> NDArray:
        """
        `NDArray(n(T+1), mT)`: Batch dynamics matrix, given by `H = G @ B`.
        """
        return self.batch_LGH[2]

    @property
    @finite_horizon_only
    def batch_H_sp(self) -> SPMatrix:
        """
        `SPMatrix(n(T+1), mT)`: Batch dynamics matrix, given by `H = G @ B`.
        """
        return self.batch_LGH_sp[2]

    @property
    @finite_horizon_only
    def batch_B(self) -> NDArray:
        """ `NDArray(nT, mT)`: Batch control matrix. """
        return self.batch_BCQR[0]

    @property
    @finite_horizon_only
    def batch_B_sp(self) -> SPMatrix:
        """ `SPMatrix(nT, mT)`: Batch control matrix. """
        return self.batch_BCQR_sp[0]

    @property
    @finite_horizon_only
    def batch_C(self) -> NDArray:
        """ `NDArray(pT, n(T+1))`: Batch observation matrix. """
        return self.batch_BCQR[1]

    @property
    @finite_horizon_only
    def batch_C_sp(self) -> SPMatrix:
        """ `SPMatrix(pT, n(T+1))`: Batch observation matrix. """
        return self.batch_BCQR_sp[1]

    @property
    @finite_horizon_only
    def batch_Q(self) -> NDArray:
        """ `NDArray(n(T+1), n(T+1))`: Batch cost matrix. """
        return self.batch_BCQR[2]

    @property
    @finite_horizon_only
    def batch_Q_sp(self) -> SPMatrix:
        """ `SPMatrix(n(T+1), n(T+1))`: Batch cost matrix. """
        return self.batch_BCQR_sp[2]

    @property
    @finite_horizon_only
    def batch_R(self) -> NDArray:
        """ `NDArray(mT, mT)`: Batch cost matrix. """
        return self.batch_BCQR[3]

    @property
    @finite_horizon_only
    def batch_R_sp(self) -> SPMatrix:
        """ `SPMatrix(mT, mT)`: Batch cost matrix. """
        return self.batch_BCQR_sp[3]

    def multiply_X_AA(
            self,
            X: NDArray,
        ) -> NDArray:
        """
        Multiplies a block lower triangular matrix X (i.e., "causal") with the
        product accumulation matrix AA. The result is given by:

        X @ AA = [X_00    0  ...     0]     [             I   0 ...     0]
                 [X_10 X_11    0 ... 0]     [           A_0   I   0 ... 0]
                 [X_20 X_21 X_22 ... 0]  @  [       A_1@A_0 A_1   I ... 0]
                 [...  ...  ...  ... 0]     [           ... ...         0]
                 [X_T0 X_T1 ...   X_TT]     [A_{T-1}@...A_0 ...     ... I]

        Args:
            X: `NDArray(n(T+1), d(T+1))` block lower triangular matrix (causal).

        Returns:
            X_AA: `NDArray(d(T+1), n(T+1))` result of the multiplication.
        """
        n, m, p, T = self.dim
        d = X.shape[0] // (T + 1)
        if not X.shape == (d*(T+1), n*(T+1)):
            raise ValueError("X must be of shape (d(T+1), n(T+1)).")
        X = X.reshape(T+1, d, T+1, n).swapaxes(1, 2)  # (T+1, T+1, d, n)

        # Assert X is lower triangular, i.e., "causal"
        M = causality_mask(d, n, T+1)
        if np.any(X[~M]):
            raise ValueError(
                "The provided (d(T+1), n(T+1)) matrix must be causal. "
                "Found some non-zero matrix X_{t, tau} with t < tau."
            )

        # Define output matrix
        X_AA = np.zeros((T+1, T+1, d, n))  # (T+1, T+1, d, n)

        # Fill diagonal blocks
        X_AA[np.diag_indices(T+1)] = X[np.diag_indices(T+1)]

        # Recursively compute the multiplication
        mask = np.zeros(T+1, dtype=bool)
        for j in range(T-1, -1, -1): # j = T-1, T-2, ..., 0
            mask[j+1] = True
            X_AA[mask, j] = X_AA[mask, j+1] @ self.A_t(j) + X[mask, j]

        # Reshape output
        X_AA = X_AA.swapaxes(1, 2).reshape(d*(T+1), n*(T+1)) # (d(T+1), n(T+1))
        return X_AA

    def multiply_AA_X(
            self,
            X: NDArray,
        ) -> NDArray:
        """
        Multiplies the product accumulation matrix AA with a block lower
        triangular matrix X (i.e., "causal"). The result is given by:

        AA @ X =  [             I   0 ...     0]     [X_00    0  ...     0]
                  [           A_0   I   0 ... 0]     [X_10 X_11    0 ... 0]
                  [       A_1@A_0 A_1   I ... 0]  @  [X_20 X_21 X_22 ... 0]
                  [           ... ...         0]     [...  ...  ...  ... 0]
                  [A_{T-1}@...A_0 ...     ... I]     [X_T0 X_T1 ...   X_TT]

        Args:
            X: `NDArray(n(T+1), d(T+1))` block lower triangular matrix (causal).

        Returns:
            AA_X: `NDArray(n(T+1), d(T+1))` result of the multiplication.
        """
        n, m, p, T = self.dim
        d = X.shape[1] // (T + 1)
        if not X.shape == (n*(T+1), d*(T+1)):
            raise ValueError("X must be of shape (n(T+1), d(T+1)).")
        X = X.reshape(T+1, n, T+1, d).swapaxes(1, 2) # (T+1, T+1, n, d)

        # Assert X is lower triangular, i.e., "causal"
        M = causality_mask(n, d, T+1)
        if np.any(X[~M]):
            raise ValueError(
                "The provided (n(T+1), d(T+1)) matrix must be causal. "
                "Found some non-zero matrix X_{t, tau} with t < tau."
            )

        # Define output matrix
        AA_X = np.zeros((T+1, T+1, n, d))  # (T+1, T+1, n, d)

        # Fill diagonal blocks
        AA_X[np.diag_indices(T+1)] = X[np.diag_indices(T+1)]

        # Recursively compute the multiplication
        mask = np.zeros(T+1, dtype=bool)
        for i in range(1, T+1, 1): # i = 1, 2, ..., T
            mask[i-1] = True
            AA_X[i, mask] = self.A_t(i-1) @ AA_X[i-1, mask] + X[i, mask]

        # Reshape output
        AA_X = AA_X.swapaxes(1, 2).reshape(n*(T+1), d*(T+1))
        return AA_X
