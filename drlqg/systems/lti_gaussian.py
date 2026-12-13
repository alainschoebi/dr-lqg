from __future__ import annotations

# Typing
from typing import Optional, cast

# NumPy
import numpy as np

# DR-LQG
from drlqg import TimeHorizon, InfiniteTimeHorizon, Matrix, Vector
from drlqg.distributions import Normal, MultivariateNormal
from drlqg.disturbances import Disturbance, StationaryNormalDisturbance
from drlqg.systems.linear import LinearSystem
from drlqg.systems.lti import LTISystem
from drlqg.systems.linear_gaussian import LinearGaussianSystem
from drlqg.utils import no_inheritance_classmethod, \
    random_positive_semi_definite_matrix

class LTIGaussianSystem(LTISystem, LinearGaussianSystem):
    """
    Linear time-invariant system with arbitrary Gaussian disturbances.
    """

    def __init__(
            self,
            A: Matrix,
            B: Matrix,
            C: Optional[Matrix] = None,
            Q: Optional[Matrix] = None,
            P: Optional[Matrix] = None,
            R: Optional[Matrix] = None,
            *,
            v: Optional[Normal] = None,
            w: Optional[Normal] = None,
            v_loc: Optional[Vector] = None,
            v_cov: Optional[Matrix] = None,
            w_loc: Optional[Vector] = None,
            w_cov: Optional[Matrix] = None,
            time_horizon: TimeHorizon = InfiniteTimeHorizon,
        ):
        """
        Args:
            A: `(n,n)` state transition matrix.
            B: `(n,m)` control matrix.

        Optional Args:
            C: `(p,n)` observation matrix. Default is an identity matrix.
            Q: `(n,n)` state cost matrix. Default is an identity matrix.
            P: `(n,n)` or `None` terminal cost matrix. Default is an identity
               matrix.
            R: `(m,m)` control cost matrix. Default is an identity matrix.

        Partially Required Args:
            v: `(n,)` process noise distribution of dimension n. Default is
               `Normal(0, I)`.
            w: `(p,)` observation noise distribution of dimension p. Default is
                `Normal(0, I)`.
            v_loc: `(n,)` process noise mean vector.
            v_cov: `(n,n)` process noise covariance matrix.
            w_loc: `(p,)` observation noise mean vector.
            w_cov: `(p,p)` observation noise covariance matrix.
            time_horizon: `(int)` or `np.inf` time horizon of the system.
                          Default is infinite horizon, i.e., `np.inf`.
        """
        # Handle None inputs
        n, m = B.shape if isinstance(B, np.ndarray) else (1, 1)
        p = n if C is None else C.shape[0] if isinstance(C, np.ndarray) else 1

        # Default values
        if all(x is None for x in [v, v_loc, v_cov]):
            v = Normal(cov=np.eye(n))
        if all(x is None for x in [w, w_loc, w_cov]):
            w = Normal(cov=np.eye(p))

        # Construct disturbances
        v_disturbance = StationaryNormalDisturbance(
            p=v, p_loc=v_loc, p_cov=v_cov, time_horizon=time_horizon
        )
        w_disturbance = StationaryNormalDisturbance(
            p=w, p_loc=w_loc, p_cov=w_cov, time_horizon=time_horizon
        )

        # Construct LTISystem
        LTISystem.__init__(
            self,
            A=A, B=B, C=C,
            Q=Q, P=P, R=R,
            v=v_disturbance.p, w=w_disturbance.p,
            time_horizon=time_horizon
        )

    @property
    def v(self) -> MultivariateNormal:
        return cast(MultivariateNormal, super().v)

    @property
    def w(self) -> MultivariateNormal:
        return cast(MultivariateNormal, super().w)

    # Random constructor
    @classmethod
    @no_inheritance_classmethod
    def random(
        cls,
        n: int = 2, m: int = 1, p: int = 1, T: int = 10,
        *,
        stable_A_t: bool = True,
        eps: float = 1e-6,
    ) -> LTIGaussianSystem:

        # Build random matrices
        A = np.random.rand(n, n)
        B = np.random.rand(n, m)
        C = np.random.rand(p, n)
        Q = random_positive_semi_definite_matrix(n)
        P = random_positive_semi_definite_matrix(n)
        R = random_positive_semi_definite_matrix(m) + eps * np.eye(m)
        v_loc = np.random.rand(n)
        w_loc = np.random.rand(p)
        v_cov = random_positive_semi_definite_matrix(n)
        w_cov = random_positive_semi_definite_matrix(p) + eps * np.eye(p)

        # Make A stable if required
        if stable_A_t: A /= np.linalg.norm(A)

        # Construct system
        return LTIGaussianSystem(
            A=A, B=B, C=C, Q=Q, P=P, R=R,
            v_loc=v_loc, v_cov=v_cov, w_loc=w_loc, w_cov=w_cov,
            time_horizon=T
        )

    # Other constructors
    @classmethod
    @no_inheritance_classmethod
    def copy_with_disturbances(
        cls,
        system: LinearSystem,
        v_t: Disturbance,
        w_t: Disturbance,
    ) -> LTIGaussianSystem:
        """
        Create a new system with the same dynamics and cost but with new
        disturbances.

        The benefit of this function is that the batch matrices `H`, `G`, `L`,
        `C`, `D`, `Q`, `R` are not recomputed since they are independent from
        the disturbances `v` and `w`.

        Args:
            system: `LTIGaussianSystem` to copy.
            v_t:    `StationaryNormalDisturbance` the new stationary Gaussian
                    process noise distributions.
            w_t:    `StationaryNormalDisturbance` the new stationary Gaussian
                    observation noise distributions.
        Returns:
            new_system: `LTIGaussianSystem` with the same dynamics and cost
                      but with new disturbances.
        """
        if not isinstance(system, LTIGaussianSystem):
            raise TypeError(
                "The system must be a LTIGaussianSystem."
            )

        if not isinstance(v_t, StationaryNormalDisturbance) or \
           not isinstance(w_t, StationaryNormalDisturbance):
            raise TypeError(
                "The disturbances must be StationaryNormalDisturbance "
                "for LTIGaussianSystem."
            )

        P = system.P if system.is_finite_horizon else None
        new_system = LTIGaussianSystem(
            A=system.A, B=system.B, C=system.C,
            Q=system.Q, P=P, R=system.R,
            v=v_t.p, w=w_t.p,
            time_horizon=system.time_horizon,
        )

        # Copy cache if it exists
        new_system._copy_cache_from(system)
        return new_system
