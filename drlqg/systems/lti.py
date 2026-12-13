from __future__ import annotations

# Typing
from typing import Optional

# NumPy
import numpy as np
from numpy.typing import NDArray

# DR-LQG
from drlqg import TimeHorizon, InfiniteTimeHorizon, Matrix
from drlqg.distributions import Distribution, Dirac
from drlqg.systems.linear import LinearSystem
from drlqg.disturbances import Disturbance, StationaryDisturbance
from drlqg.utils import no_inheritance_classmethod

class LTISystem(LinearSystem):
    """
    Linear time-invariant system with arbitrary disturbances.

    Additional Properties:
        A: `(n,n)` state transition matrix.
        B: `(n,m)` control matrix.
        C: `(p,n)` observation matrix.
        Q: `(n,n)` state cost matrix.
        P: `(n,n)` or `None` terminal cost matrix.
        R: `(m,m)` control cost matrix.
        v: `(n,)` process noise distribution of dimension n.
        w: `(p,)` observation noise distribution of dimension p.
        v_mean: `(n,)` process noise mean vector.
        v_cov: `(n,n)` process noise covariance matrix.
        w_mean: `(p,)` observation noise mean vector.
        w_cov: `(p,p)` observation noise covariance matrix.
    """

    def __init__(
            self,
            A: Matrix,
            B: Matrix,
            C: Optional[Matrix] = None,
            Q: Optional[Matrix] = None,
            P: Optional[Matrix] = None,
            R: Optional[Matrix] = None,
            v: Optional[Distribution] = None,
            w: Optional[Distribution] = None,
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
            v: `(n,)` process noise distribution. Default is no noise.
            w: `(p,)` observation noise distribution. Default is no noise.
            time_horizon: `(int)` or `np.inf` time horizon of the system.
                          Default is infinite horizon, i.e., `np.inf`.
        """

        # Handle None inputs
        n, m = B.shape if isinstance(B, np.ndarray) else (1, 1)
        p = n if C is None else C.shape[0] if isinstance(C, np.ndarray) else 1
        if C is None: C = np.eye(n)
        if Q is None: Q = np.zeros((n, n))
        if R is None: R = np.zeros((m, m))
        if v is None: v = Dirac(loc=np.zeros(n))
        if w is None: w = Dirac(loc=np.zeros(p))

        # Construct LinearSystem
        LinearSystem.__init__(
            self,
            A_t=lambda t: A, B_t=lambda t: B, C_t=lambda t: C,
            Q_t=lambda t: Q, P=P, R_t=lambda t: R,
            v_t=lambda t: v, w_t=lambda t: w,
            time_horizon=time_horizon
        )

    # Properties
    @property
    def A(self) -> NDArray:
        return self.A_t(0)

    @property
    def B(self) -> NDArray:
        return self.B_t(0)

    @property
    def C(self) -> NDArray:
        return self.C_t(0)

    @property
    def Q(self) -> NDArray:
        return self.Q_t(0)

    # Note: self.P is provided by the parent `LinearSystem` class.

    @property
    def R(self) -> NDArray:
        return self.R_t(0)

    @property
    def v(self) -> Distribution[np.ndarray]:
        return self.v_t(0)

    @property
    def w(self) -> Distribution[np.ndarray]:
        return self.w_t(0)

    @property
    def v_mean(self) -> NDArray:
        return self.v.mean

    @property
    def v_cov(self) -> NDArray:
        return self.v.cov

    @property
    def w_mean(self) -> NDArray:
        return self.w.mean

    @property
    def w_cov(self) -> NDArray:
        return self.w.cov

    # Positive definitess checks
    def R_t_appear_positive_definite(self) -> bool:
        """
        `bool` whether or not the control cost matrices `R_t` appear positive
        definite.
        """
        return np.linalg.det(self.R) > 1e-20

    def w_t_cov_appear_positive_definite(self) -> bool:
        """
        `bool` whether or not the observation noise covariance matrices
        `w_t_cov` appear positive definite.
        """
        return np.linalg.det(self.w_cov) > 1e-20

    # Change horizon
    def change_horizon(
            self,
            T: int,
        ) -> None:
        """
        Change the time horizon of the system to the given time horizon `T`.
        """
        if not isinstance(T, int) or T <= 0:
            raise ValueError(
                f"The provided time horizon T must be a positive integer. "
                f"Got {T}."
            )

        # Clear cache
        self._clear_cache()

        # Verify that Q_t(t) = P for all t
        if self.is_finite_horizon and not np.all(self.P == self.Q):
            raise ValueError(
                "Changing the horizon is only supported for systems where "
                "the terminal cost matrix P is equal to the state cost matrix "
                "Q. This is to avoid any ambiguities in the process."
            )
            # -> no need to update P
        # Set P since system is becoming finite horizon
        if self.is_infinite_horizon:
            self._LinearSystem__P = self.Q

        # Change horizon
        self._System__time_horizon = T

    # Other constructors
    @classmethod
    @no_inheritance_classmethod
    def copy_with_disturbances(
        cls,
        system: LinearSystem,
        v_t: Disturbance,
        w_t: Disturbance,
    ) -> LTISystem:
        """
        Create a new system with the same dynamics and cost but with new
        disturbances.

        The benefit of this function is that the batch matrices `H`, `G`, `L`,
        `C`, `D`, `Q`, `R` are not recomputed since they are independent from
        the disturbances `v` and `w`.

        Args:
            system: `LinearSystem` to copy.
            v_t: `Disturbance` the new stationary process noise distributions.
            w_t: `Disturbance` the new stationary measurement noise distributions.

        Returns:
            new_system: `LTISystem` with the same dynamics and cost but with
                       new disturbances.
        """
        if not isinstance(system, LTISystem):
            raise TypeError(
                "The system must be a LTISystem."
            )

        if not isinstance(v_t, StationaryDisturbance) or \
           not isinstance(w_t, StationaryDisturbance):
            raise TypeError(
                "The disturbances must be StationaryDisturbance "
                "for LTISystem."
            )

        P = system.P if system.is_finite_horizon else None
        new_system = LTISystem(
            A=system.A, B=system.B, C=system.C,
            Q=system.Q, P=P, R=system.R,
            v=v_t.p, w=w_t.p,
            time_horizon=system.time_horizon,
        )

        # Copy cache if it exists
        new_system._copy_cache_from(system)
        return new_system
