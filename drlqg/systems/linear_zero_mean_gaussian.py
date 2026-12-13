from __future__ import annotations

# Typing
from typing import Callable, Optional, Sequence

# NumPy
import numpy as np
from numpy.typing import NDArray

# DR-LQG
from drlqg import Timestep, TimeHorizon, InfiniteTimeHorizon, Matrix
from drlqg.systems.linear import LinearSystem
from drlqg.systems.linear_gaussian import LinearGaussianSystem
from drlqg.distributions import Normal
from drlqg.disturbances import Disturbance, ZeroMeanNormalDisturbance
from drlqg.utils import no_inheritance_classmethod, \
    random_positive_semi_definite_matrix

class LinearZeroMeanGaussianSystem(LinearGaussianSystem):
    """
    Linear time-varying system with zero-mean Gaussian disturbances.

    """

    # Constructors
    def __init__(
            self,
            A_t: Callable[[Timestep], Matrix],
            B_t: Callable[[Timestep], Matrix],
            C_t: Callable[[Timestep], Matrix],
            Q_t: Callable[[Timestep], Matrix],
            P: Optional[Matrix],
            R_t: Callable[[Timestep], Matrix],
            v_t_cov: Callable[[Timestep], Matrix],
            w_t_cov: Callable[[Timestep], Matrix],
            time_horizon: TimeHorizon = InfiniteTimeHorizon,
        ):
        """
        Args:
            A_t: `(n,n)` state transition matrix at timestep `t`.
            B_t: `(n,m)` control matrix at timestep `t`.
            C_t: `(p,n)` observation matrix at timestep `t`.
            Q_t: `(n,n)` state cost matrix at timestep `t`.
            P: `(n,n)` or `None` terminal cost matrix.
            R_t: `(m,m)` control cost matrix at timestep `t`.
            v_t_cov: `(n,n)` process noise covariance matrix at timestep `t`.
            w_t_cov: `(p,p)` observation noise covariance matrix at
                     timestep `t`.

        Optional Args:
            time_horizon: `(int)` or `np.inf` time horizon of the system.
                          Default is infinite horizon, i.e., `np.inf`.
        """
        # Construct disturbances
        v_disturbance = ZeroMeanNormalDisturbance(
            p_t_cov=v_t_cov, time_horizon=time_horizon
        )
        w_disturbance = ZeroMeanNormalDisturbance(
            p_t_cov=w_t_cov, time_horizon=time_horizon
        )

        # Construct LinearSystem
        LinearGaussianSystem.__init__(
            self,
            A_t=A_t, B_t=B_t, C_t=C_t, Q_t=Q_t, P=P, R_t=R_t,
            v_t=v_disturbance, w_t=w_disturbance,
            time_horizon=time_horizon,
        )

    @classmethod
    @no_inheritance_classmethod
    def from_lists(
        cls,
        A_t: Sequence[Matrix] | NDArray,
        B_t: Sequence[Matrix] | NDArray,
        C_t: Sequence[Matrix] | NDArray,
        Q_t: Sequence[Matrix] | NDArray,
        P: Optional[Matrix],
        R_t: Sequence[Matrix] | NDArray,
        v_t_cov: Sequence[Matrix] | NDArray,
        w_t_cov: Sequence[Matrix] | NDArray,
        time_horizon: int,
    ) -> LinearZeroMeanGaussianSystem:
        """
        Create a linear time-varying system with Gaussian disturbances from
        lists of matrices.
        """
        # Check lengths
        for x in [A_t, B_t, C_t, Q_t, R_t, v_t_cov, w_t_cov]:
            if not len(x) == time_horizon:
                raise ValueError(
                    "All lists must have length equal to the time horizon."
                )

        # Convert to lambda functions
        A_t_lambda = lambda t: A_t[t]
        B_t_lambda = lambda t: B_t[t]
        C_t_lambda = lambda t: C_t[t]
        Q_t_lambda = lambda t: Q_t[t]
        R_t_lambda = lambda t: R_t[t]
        v_t_cov_lambda = lambda t: v_t_cov[t]
        w_t_cov_lambda = lambda t: w_t_cov[t]

        # Create system
        return LinearZeroMeanGaussianSystem(
            A_t=A_t_lambda, B_t=B_t_lambda, C_t=C_t_lambda,
            Q_t=Q_t_lambda, P=P, R_t=R_t_lambda,
            v_t_cov=v_t_cov_lambda, w_t_cov=w_t_cov_lambda,
            time_horizon=time_horizon
        )

    # Other constructors
    @classmethod
    @no_inheritance_classmethod
    def copy_with_disturbances(
        cls,
        system: LinearSystem,
        v_t: Disturbance,
        w_t: Disturbance,
    ) -> LinearZeroMeanGaussianSystem:
        """
        Create a new system with the same dynamics and cost but with new
        disturbances.

        The benefit of this function is that the batch matrices `H`, `G`, `L`,
        `C`, `D`, `Q`, `R` are not recomputed since they are independent from
        the disturbances `v_t` and `w_t`.

        Args:
            system: `LinearZeroMeanGaussianSystem` to copy.
            v_t:   `ZeroMeanNormalDisturbance` the new zero-mean Gaussian process
                   noise distributions.
            w_t:   `ZeroMeanNormalDisturbance` the new zero-mean Gaussian
                   measurement noise distributions.

        Returns:
            new_system: `LinearZeroMeanGaussianSystem` with the same dynamics and
                        cost but with new disturbances.
        """
        if not isinstance(system, LinearZeroMeanGaussianSystem):
            raise TypeError(
                "The system must be a LinearZeroMeanGaussianSystem."
            )

        if not isinstance(v_t, ZeroMeanNormalDisturbance) or \
           not isinstance(w_t, ZeroMeanNormalDisturbance):
            raise TypeError(
                "The disturbances must be ZeroMeanNormalDisturbance "
                "for LinearZeroMeanGaussianSystem."
            )

        P = system.P if system.is_finite_horizon else None
        new_system = LinearZeroMeanGaussianSystem(
            A_t=system.A_t, B_t=system.B_t, C_t=system.C_t,
            Q_t=system.Q_t, P=P, R_t=system.R_t,
            v_t_cov=lambda t: v_t(t).cov,
            w_t_cov=lambda t: w_t(t).cov,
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
        n: int = 2, m: int = 1, p: int = 1, T: int = 10,
        *,
        stable_A_t: bool = True,
        eps: float = 1e-6
    ) -> LinearZeroMeanGaussianSystem:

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
        v_t_cov = [random_positive_semi_definite_matrix(n) for _ in range(T)]
        w_t_cov = [random_positive_semi_definite_matrix(p) + eps * np.eye(p) \
                   for _ in range(T)]

        # Make A_t stable if required
        if stable_A_t:
            A_t = np.array(A_t)
            A_t = A_t / np.linalg.norm(A_t, axis=(-2, -1), ord=2, keepdims=True)

        # Construct system
        return LinearZeroMeanGaussianSystem.from_lists(
            A_t=A_t, B_t=B_t, C_t=C_t, Q_t=Q_t, P=P, R_t=R_t,
            v_t_cov=v_t_cov, w_t_cov=w_t_cov, time_horizon=T
        )
