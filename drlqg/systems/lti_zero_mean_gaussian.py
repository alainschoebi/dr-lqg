from __future__ import annotations

# Typing
from typing import Optional

# NumPy
import numpy as np
from numpy.typing import NDArray

# DR-LQG
from drlqg import TimeHorizon, InfiniteTimeHorizon, Matrix
from drlqg.disturbances import Disturbance, StationaryZeroMeanNormalDisturbance
from drlqg.systems.linear import LinearSystem
from drlqg.systems.lti_gaussian import LTIGaussianSystem
from drlqg.systems.linear_zero_mean_gaussian import \
      LinearZeroMeanGaussianSystem
from drlqg.utils import no_inheritance_classmethod, \
    random_positive_semi_definite_matrix, no_inheritance_method
from drlqg.disturbances import StationaryZeroMeanNormalDisturbance

class LTIZeroMeanGaussianSystem(LTIGaussianSystem,
                                LinearZeroMeanGaussianSystem):
    """
    Linear time-invariant system with zero-mean Gaussian disturbances.
    """

    def __init__(
            self,
            A: Matrix,
            B: Matrix,
            C: Optional[Matrix] = None,
            Q: Optional[Matrix] = None,
            P: Optional[Matrix] = None,
            R: Optional[Matrix] = None,
            v_cov: Optional[Matrix] = None,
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
            v_cov: `(n,n)` process noise covariance matrix. Default is an
                   identity matrix.
            w_cov: `(p,p)` observation noise covariance matrix. Default is an
                   identity matrix.
            time_horizon: `(int)` or `np.inf` time horizon of the system.
                          Default is infinite horizon, i.e., `np.inf`.
        """
        # Handle None inputs
        n, m = B.shape if isinstance(B, np.ndarray) else (1, 1)
        p = n if C is None else C.shape[0] if isinstance(C, np.ndarray) else 1

        # Build zero means
        v_loc, w_loc = None, None
        if v_cov is not None:
            v_loc = np.zeros(n) if isinstance(v_cov, np.ndarray) else 0
        if w_cov is not None:
            w_loc = np.zeros(p) if isinstance(w_cov, np.ndarray) else 0

        # Construct LTIGaussianSystem
        LTIGaussianSystem.__init__(
            self,
            A=A, B=B, C=C,
            Q=Q, P=P, R=R,
            v_loc=v_loc, v_cov=v_cov, w_loc=w_loc, w_cov=w_cov,
            time_horizon=time_horizon
        )

    # Random constructor
    @classmethod
    @no_inheritance_classmethod
    def random(
        cls,
        n: int = 2, m: int = 1, p: int = 1, T: int = 10,
        *,
        stable_A_t: bool = True,
        eps: float = 1e-6,
    ) -> LTIZeroMeanGaussianSystem:

        # Build random matrices
        A = np.random.rand(n, n)
        B = np.random.rand(n, m)
        C = np.random.rand(p, n)
        Q = random_positive_semi_definite_matrix(n)
        P = random_positive_semi_definite_matrix(n)
        R = random_positive_semi_definite_matrix(m) + eps * np.eye(m)
        v_cov = random_positive_semi_definite_matrix(n)
        w_cov = random_positive_semi_definite_matrix(p) + eps * np.eye(p)

        # Make A stable if required
        if stable_A_t: A /= np.linalg.norm(A)

        # Construct system
        return LTIZeroMeanGaussianSystem(
            A=A, B=B, C=C, Q=Q, P=P, R=R,
            v_cov=v_cov, w_cov=w_cov, time_horizon=T
        )

    # Other constructors
    @classmethod
    @no_inheritance_classmethod
    def copy_with_disturbances(
        cls,
        system: LinearSystem,
        v_t: Disturbance,
        w_t: Disturbance,
    ) -> LTIZeroMeanGaussianSystem:
        """
        Create a new system with the same dynamics and cost but with new
        disturbances.

        The benefit of this function is that the batch matrices `H`, `G`, `L`,
        `C`, `D`, `Q`, `R` are not recomputed since they are independent from
        the disturbances `v_t` and `w_t`.

        Args:
            system: `LTIZeroMeanGaussianSystem` to copy.
            v_t: `StationaryZeroMeanNormalDisturbance` the new stationary
                 zero-mean Gaussian process noise distributions.
            w_t: `StationaryZeroMeanNormalDisturbance` the new stationary
                 zero-mean Gaussian measurement noise distributions.

        Returns:
            new_system: `LTIZeroMeanGaussianSystem` with the same dynamics and
                        cost but with new disturbances.
        """
        if not isinstance(system, LTIZeroMeanGaussianSystem):
            raise TypeError(
                "The system must be a LTIZeroMeanGaussianSystem."
            )

        if not isinstance(v_t, StationaryZeroMeanNormalDisturbance) or \
           not isinstance(w_t, StationaryZeroMeanNormalDisturbance):
            raise TypeError(
                "The disturbances must be StationaryZeroMeanNormalDisturbance "
                "for LTIZeroMeanGaussianSystem."
            )

        P = system.P if system.is_finite_horizon else None
        new_system = LTIZeroMeanGaussianSystem(
            A=system.A, B=system.B, C=system.C,
            Q=system.Q, P=P, R=system.R,
            v_cov=v_t.p.cov, w_cov=w_t.p.cov,
            time_horizon=system.time_horizon,
        )

        # Copy cache if it exists
        new_system._copy_cache_from(system)
        return new_system
