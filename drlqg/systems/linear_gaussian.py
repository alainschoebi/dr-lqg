from __future__ import annotations

# Typing
from typing import Callable, Optional, overload, cast

# NumPy
import numpy as np
from numpy.typing import NDArray

# DR-LQG
from drlqg import Timestep, TimeHorizon, InfiniteTimeHorizon, Matrix, Vector
from drlqg.systems.linear import LinearSystem
from drlqg.disturbances import Disturbance, NormalDisturbance
from drlqg.distributions import Normal
from drlqg.utils import no_inheritance_classmethod, time_bounded, \
    random_positive_semi_definite_matrix

# Utils
from alutils import get_logger
logger = get_logger(__name__)

class LinearGaussianSystem(LinearSystem):
    """
    Linear time-varying system with arbitrary Gaussian disturbances.
    """

    # Constructors
    @overload
    def __init__(
        self,
        A_t: Callable[[Timestep], Matrix],
        B_t: Callable[[Timestep], Matrix],
        C_t: Callable[[Timestep], Matrix],
        Q_t: Callable[[Timestep], Matrix],
        P: Optional[Matrix],
        R_t: Callable[[Timestep], Matrix],
        *,
        v_t: Callable[[Timestep], Normal],
        w_t: Callable[[Timestep], Normal],
        time_horizon: TimeHorizon = ...,
    ) -> None: ...

    @overload
    def __init__(
        self,
        A_t: Callable[[Timestep], Matrix],
        B_t: Callable[[Timestep], Matrix],
        C_t: Callable[[Timestep], Matrix],
        Q_t: Callable[[Timestep], Matrix],
        P: Optional[Matrix],
        R_t: Callable[[Timestep], Matrix],
        *,
        v_t_loc: Callable[[Timestep], Vector],
        v_t_cov: Callable[[Timestep], Matrix],
        w_t_loc: Callable[[Timestep], Vector],
        w_t_cov: Callable[[Timestep], Matrix],
        time_horizon: TimeHorizon = ...,
    ) -> None: ...

    def __init__(
            self,
            A_t: Callable[[Timestep], Matrix],
            B_t: Callable[[Timestep], Matrix],
            C_t: Callable[[Timestep], Matrix],
            Q_t: Callable[[Timestep], Matrix],
            P: Optional[Matrix],
            R_t: Callable[[Timestep], Matrix],
            *,
            v_t: Optional[Callable[[Timestep], Normal]] = None,
            w_t: Optional[Callable[[Timestep], Normal]] = None,
            v_t_loc: Optional[Callable[[Timestep], Vector]] = None,
            v_t_cov: Optional[Callable[[Timestep], Matrix]] = None,
            w_t_loc: Optional[Callable[[Timestep], Vector]] = None,
            w_t_cov: Optional[Callable[[Timestep], Matrix]] = None,
            time_horizon: TimeHorizon = InfiniteTimeHorizon,
        ):
        """
        Args:
            A_t: `(n,n)` state transition matrices at timestep `t`.
            B_t: `(n,m)` control matrices at timestep `t`.
            C_t: `(p,n)` observation matrices at timestep `t`.
            Q_t: `(n,n)` state cost matrices at timestep `t`.
            P: `(n,n)` or `None` terminal cost matrix.
            R_t: `(m,m)` control cost matrices at timestep `t`.

        Partially Required Args:
            v_t: `(n,)` process noise distribution at timestep `t`.
            w_t: `(p,)` observation noise distribution at timestep `t`.
            v_t_loc: `(n,)` process noise mean vectors at timestep `t`.
            w_t_loc: `(p,)` observation noise mean vectors at timestep `t`.
            v_t_cov: `(n,n)` process noise covariance matrices at timestep `t`.
            w_t_cov: `(p,p)` observation noise covariance matrices at
                     timestep `t`.

        Note:
            Either (`v_t` and `w_t`) or (`v_t_loc`, `v_t_cov`, `w_t_loc`,
            `w_t_cov`) must be provided.

        Optional Args:
            time_horizon: `(int)` or `np.inf` time horizon of the system.
                          Default is infinite horizon, i.e., `np.inf`.
        """
        # Construct disturbances
        v_disturbance = NormalDisturbance(
            p_t=v_t, p_t_loc=v_t_loc, p_t_cov=v_t_cov, time_horizon=time_horizon
        )
        w_disturbance = NormalDisturbance(
            p_t=w_t, p_t_loc=w_t_loc, p_t_cov=w_t_cov, time_horizon=time_horizon
        )

        # Construct LinearSystem
        LinearSystem.__init__(
            self,
            A_t=A_t, B_t=B_t, C_t=C_t,
            Q_t=Q_t, P=P, R_t=R_t,
            v_t=v_disturbance, w_t=w_disturbance,
            time_horizon=time_horizon,
        )

    @classmethod
    @no_inheritance_classmethod
    def from_lists(
        cls,
        A_t: list[Matrix] | NDArray,
        B_t: list[Matrix] | NDArray,
        C_t: list[Matrix] | NDArray,
        Q_t: list[Matrix] | NDArray,
        P: Optional[Matrix],
        R_t: list[Matrix] | NDArray,
        *,
        v_t: Optional[list[Normal]] = None,
        w_t: Optional[list[Normal]] = None,
        v_t_loc: Optional[list[Vector] | NDArray] = None,
        v_t_cov: Optional[list[Matrix] | NDArray] = None,
        w_t_loc: Optional[list[Vector] | NDArray] = None,
        w_t_cov: Optional[list[Matrix] | NDArray] = None,
        time_horizon: Optional[int] = None,
    ) -> LinearGaussianSystem:
        """
        Linear Gaussian system constructor from list of matrices, vector, and
        distributions.
        """
        # Check lengths
        if time_horizon is None: time_horizon = len(A_t)
        vars = [A_t, B_t, C_t, Q_t, R_t,
                v_t, w_t, v_t_loc, v_t_cov, w_t_loc, w_t_cov]
        if not all(x is None or len(x) == time_horizon for x in vars):
            raise ValueError(
                "All provided lists must have length equal to the time horizon."
            )

        # Convert to lambda functions
        A_t_lambda = lambda t: A_t[t]
        B_t_lambda = lambda t: B_t[t]
        C_t_lambda = lambda t: C_t[t]
        Q_t_lambda = lambda t: Q_t[t]
        R_t_lambda = lambda t: R_t[t]
        v_t_lambda = None if v_t is None else lambda t: v_t[t]
        w_t_lambda = None if w_t is None else lambda t: w_t[t]
        v_t_loc_lambda = None if v_t_loc is None else lambda t: v_t_loc[t]
        v_t_cov_lambda = None if v_t_cov is None else lambda t: v_t_cov[t]
        w_t_loc_lambda = None if w_t_loc is None else lambda t: w_t_loc[t]
        w_t_cov_lambda = None if w_t_cov is None else lambda t: w_t_cov[t]

        # Create system
        return LinearGaussianSystem(
            A_t=A_t_lambda, B_t=B_t_lambda, C_t=C_t_lambda,
            Q_t=Q_t_lambda, P=P, R_t=R_t_lambda,
            v_t=v_t_lambda, w_t=w_t_lambda,
            v_t_loc=v_t_loc_lambda, v_t_cov=v_t_cov_lambda,
            w_t_loc=w_t_loc_lambda, w_t_cov=w_t_cov_lambda,
            time_horizon=time_horizon
        )

    @time_bounded("T-1")
    def v_t(self, t: Timestep) -> Normal:
        return cast(Normal, super().v_t(t))

    @time_bounded("T-1")
    def w_t(self, t: Timestep) -> Normal:
        return cast(Normal, super().w_t(t))

    # Other constructors
    @classmethod
    @no_inheritance_classmethod
    def copy_with_disturbances(
        cls,
        system: LinearSystem,
        v_t: Disturbance,
        w_t: Disturbance,
    ) -> LinearGaussianSystem:
        """
        Create a new system with the same dynamics and cost but with new
        disturbances.

        The benefit of this function is that the batch matrices `H`, `G`, `L`,
        `C`, `D`, `Q`, `R` are not recomputed since they are independent from
        the disturbances `v_t` and `w_t`.

        Args:
            system: `LinearGaussianSystem` to copy.
            v_t: `NormalDisturbance` the new Gaussian process noise
                  distributions.
            w_t: `NormalDisturbance` the new Gaussian measurement noise
                   distributions.

        Returns:
            new_system: `LinearGaussianSystem` with the same dynamics and cost
                        but with new disturbances.
        """
        if not isinstance(system, LinearGaussianSystem):
            raise TypeError(
                "The system must be a LinearGaussianSystem."
            )

        if not isinstance(v_t, NormalDisturbance) or \
           not isinstance(w_t, NormalDisturbance):
            raise TypeError(
                "The disturbances must be NormalDisturbance "
                "for LinearGaussianSystem."
            )

        P = system.P if system.is_finite_horizon else None
        new_system = LinearGaussianSystem(
            A_t=system.A_t, B_t=system.B_t, C_t=system.C_t,
            Q_t=system.Q_t, P=P, R_t=system.R_t,
            v_t=v_t, w_t=w_t,
            time_horizon=system.time_horizon,
        )

        # Copy cache if it exists
        new_system._copy_cache_from(system)
        return new_system

    # Random constructor
    @classmethod
    @no_inheritance_classmethod
    def random(
        cls,
        n: int = 1, m: int = 1, p: int = 1, T: int = 10,
        *,
        stable_A_t: bool = True,
        eps: float = 1e-6
    ) -> LinearGaussianSystem:

        # Check time horizon
        if np.isinf(T):
            raise NotImplementedError(
                f"Random `{cls.__name__}` with infinite horizon is not " +
                "supported yet."
            )

        # Build random matrices
        A_t = [np.random.rand(n, n) for _ in range(T)]
        B_t = [np.random.rand(n, m) for _ in range(T)]
        C_t = [np.random.rand(p, n) for _ in range(T)]
        Q_t = [random_positive_semi_definite_matrix(n) for _ in range(T)]
        P = random_positive_semi_definite_matrix(n)
        R_t = [random_positive_semi_definite_matrix(m) + eps * np.eye(m) \
               for _ in range(T)]
        v_t_loc = [np.random.randn(n) for _ in range(T)]
        w_t_loc = [np.random.randn(p) for _ in range(T)]
        v_t_cov = [random_positive_semi_definite_matrix(n) for _ in range(T)]
        w_t_cov = [random_positive_semi_definite_matrix(p) + eps * np.eye(p) \
                   for _ in range(T)]

        # Make A_t stable if required
        if stable_A_t:
            A_t = np.array(A_t)
            A_t_norm = np.linalg.norm(A_t, axis=(-2, -1), ord=2, keepdims=True)
            A_t_norm = np.maximum(A_t_norm, 1)
            A_t = A_t / A_t_norm

        # Construct system
        return LinearGaussianSystem.from_lists(
            A_t=A_t, B_t=B_t, C_t=C_t, Q_t=Q_t, P=P, R_t=R_t,
            v_t_loc=v_t_loc, v_t_cov=v_t_cov,
            w_t_loc=w_t_loc, w_t_cov=w_t_cov, time_horizon=T
        )
