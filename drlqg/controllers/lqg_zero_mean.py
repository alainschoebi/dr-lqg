from __future__ import annotations

# Typing
from typing import Optional, Literal, cast

# NumPy
import numpy as np
from numpy.typing import NDArray

# SciPy
import scipy as sp
from scipy import sparse

# DR-LQG
from drlqg import Timestep
from drlqg.systems import LinearZeroMeanGaussianSystem, LinearSystem
from drlqg.controllers.controller import Controller
from drlqg.controllers.lqr import LQRController
from drlqg.controllers.history_affine_controller import HistoryAffineController
from drlqg.distributions import Normal, Distribution
from drlqg.utils import product_accumulation_matrix
from drlqg.controllers.utils import for_finite_horizon_controllers_only

# Utils
from alutils import kalman_filter as kf
from alutils import get_logger
logger = get_logger(__name__)

class LQGZeroMeanController(HistoryAffineController):
    """
    Linear Quadratic Gaussian (LQG) controller for linear time-varying systems
    with zero-mean Gaussian process and measurement disturbances.

    Note: the initial state distribution can be any `Normal` distribution with
          potentially nonzero mean.

    Note: the associated system must have positive definite `R_t` and `w_t_cov`
          matrices for all timesteps.
    """

    def __init__(
            self,
            system: LinearZeroMeanGaussianSystem,
            initial_state: Normal
        ):
        """
        Build a LQG controller for a linear zero-mean Gaussian system.

        Note: the system must have positive definite `R_t` and `w_t_cov`
              matrices for all timesteps.

        Inputs
        - system:        `LinearZeroMeanGaussianSystem` system.
        - initial_state: `Normal` initial state distribution of the system.
        """
        # Note: the constructor of `HistoryAffineController` is not being
        #       called on purpose, as we only want to set the `U` and `q`
        #       if they are needed. The properties `U`, `U_t_tau`, `q`,
        #       `q_t_tau` are overridden in this class. The `_control_input`
        #       and `analytical_expected_cost`` methods are also overridden.
        Controller.__init__(self, time_horizon=system.time_horizon)

        if not isinstance(system, LinearZeroMeanGaussianSystem):
            raise ValueError(
                "The `LQGZeroMeanController` is only compatible with " +
                "`LinearZeroMeanGaussianSystem` systems."
            )

        # Verify that matrices measurement noise covariance matrices are
        # positive definite (>0)
        if not system.w_t_cov_appear_positive_definite():
            raise ValueError(
                "The LQG controller can only handle linear systems with " +
                "positive definite measurement noise covariance matrices, " +
                "i.e., `w_t_cov(t) > 0` for all t."
            )
        # Verify that the control input cost matrices `R_t` are positive
        # definite (>0)
        if not system.R_t_appear_positive_definite():
            raise ValueError(
                "The LQG controller can only handle linear systems with " +
                "positive definite control input cost matrices, i.e., " +
                "`R_t > 0` for all t."
            )

        # LQR controller
        self.__lqr_controller = LQRController(system)

        # Dimensions checks
        if not isinstance(initial_state, Normal):
            raise ValueError(
                "Initial state estimate must be a Normal distribution."
            )
        initial_state = initial_state.to_ndarray_distribution(ndarray_ok=True)
        if not initial_state.dim == system.n:
            raise ValueError(
                "Initial state estimate distribution must have dimension `n`."
            )

        # Batch matrices
        self.__U, self.__q = None, None
        self.__U_t_tau, self.__q_t = None, None

        self.__system = system
        self.__initial_state = initial_state
        self.reset()

    def reset(self) -> None:
        super().reset()
        self.lqr_controller.reset()
        self.__x_p = self.init_state_distribution.mean
        self.__P_p = self.init_state_distribution.cov

    def _control_input(self, observation: NDArray) -> NDArray:

        A_t, B_t, C_t = self.system.A_t, self.system.B_t, self.system.C_t
        v_t_cov, w_t_cov = self.system.v_t_cov, self.system.w_t_cov

        t = self.timestep
        if not np.linalg.det(w_t_cov(t)) > 1e-20:
            raise ValueError(
                "The measurement noise covariance matrix `w_t_cov(t)` is not " +
                "positive definite."
            )

        # Measurement update for the given observation
        z_t = observation
        x_m, P_m = kf.measurement_update(
            self.x_p, self.P_p, z_t, H=C_t(t), R=w_t_cov(t)
        )

        # LQR controller evaluated at the current state estimate x_m
        if not t == self.lqr_controller.timestep:
            raise ValueError("LQR controller timestep is not synchronized.")
        u_t = self.lqr_controller(x_m)

        # Prior update for the chosen control input
        b = B_t(t) @ u_t
        self.__x_p, self.__P_p = kf.prior_update(
            x_m, P_m, A=A_t(t), b=b, Q=v_t_cov(t)
        )
        return u_t

    # Properties
    @property
    def system(self) -> LinearZeroMeanGaussianSystem:
        """ `LinearZeroMeanGaussianSystem` associated with the controller. """
        return self.__system

    @property
    def lqr_controller(self) -> LQRController:
        """ `LQRController` associated with the LQG controller. """
        return self.__lqr_controller

    @property
    def init_state_distribution(self) -> Normal:
        """ `Normal` initial state distribution of the associated system. """
        return self.__initial_state

    @property
    def infinite_horizon(self) -> bool:
        """ `bool` indicating if the system is infinite horizon. """
        return self.lqr_controller.infinite_horizon

    @property
    def x_p(self) -> NDArray:
        """ `NDArray(n,)` the current prior state estimate. """
        return self.__x_p

    @property
    def P_p(self) -> NDArray:
        """ `NDArray(n,n)` the current prior state covariance matrix. """
        return self.__P_p

    # Override properties from `HistoryAffineController`
    @property
    @for_finite_horizon_controllers_only
    def U_t_tau(self) -> NDArray:
        if self.__U_t_tau is None:
            self._compute_batch_Uq()
        return cast(NDArray, self.__U_t_tau)

    @property
    @for_finite_horizon_controllers_only
    def q_t(self) -> NDArray:
        if self.__q_t is None:
            self._compute_batch_Uq()
        return cast(NDArray, self.__q_t)

    @property
    @for_finite_horizon_controllers_only
    def U(self) -> NDArray:
        """ `NDArray(mT, pT)` batch matrix `U` such that `u = U @ y + q`. """
        return self.batch_Uq[0]

    @property
    @for_finite_horizon_controllers_only
    def q(self) -> NDArray:
        """ `NDArray(mT,)` batch vector `q` such that `u = U @ y + q`. """
        return self.batch_Uq[1]

    # Batch representation
    @property
    @for_finite_horizon_controllers_only
    def batch_Uq(self) -> tuple[NDArray, NDArray]:
        """
        Get matrices `U`, `q` such that u = U @ y + q, where:
            u = (u_0, u_1, ..., u_{T-1}) in R^{mT},
            y = (y_0, y_1, ..., y_{T-1}) in R^{pT}.

        Returns
        - U: `NDArray(mT, pT)` matrix.
        - q: `NDArray(mT,)` vector.

        Note: could be made more efficient, by avoiding repetitive computations
              e.g., matrix inversions, KF, P-recursion etc.
        """
        if self.__U is None or self.__q is None:
            self._compute_batch_Uq()
        return cast(np.ndarray, self.__U), cast(np.ndarray, self.__q)

    @for_finite_horizon_controllers_only
    def _compute_batch_Uq(self) -> None:
        """
        Compute the batch matrices `U`, `q`.
        """
        if not self.__U is None or not self.__q is None:
            raise ValueError(
                "The batch matrices have already been computed. Use " +
                "`batch_Uq` to retrieve them."
            )

        def transpose(X: NDArray):
            return X.swapaxes(-1, -2)

        # System dimensions and matrices
        n, m, p, T = self.system.dim

        A = self.system.A_t_array() # (T, n, n)
        B = self.system.B_t_array() # (T, n, m)
        C = self.system.C_t_array() # (T, p, n)
        R = self.system.R_t_array() # (T, m, m)
        W = self.system.w_t_cov_array()

        P_t = self.lqr_controller.P_t
        P = np.array([P_t(t) for t in range(T+1)]) # (T+1, n, n)

        RBPB_inv = np.linalg.inv(
                R[:] + transpose(B[:]) @ P[1:] @ B[:]
        ) # (T, m, m)
        W_inv = np.linalg.inv(W) # (T, p, p)

        # Compute estimator covariance matrices
        Sigma_p, Sigma_m = self.compute_estimator_covariance_matrices()

        # Compute matrices D: (T, n, p)
        D = Sigma_m @ transpose(C) @ W_inv # (T, n, p)
        DD = sparse.block_diag(D) # (nT, pT)

        # Compute matrices L: (T-1, n, n)
        L = np.eye(n) - D[1:] @ C[1:]
        L = L @ (np.eye(n) - B[:] @ RBPB_inv[:] @ transpose(B[:]) @ P[1:])[:-1]
        L = L @ A[:-1]
        LL = product_accumulation_matrix(L) # (nT, nT)

        # ----------------------------------------------------------------------
        # Other approach to verify (TODO)
        LLL = np.zeros((T, T, n, p))
        LLL[0, 0] = D[0]
        for i in range(1, T):
            LLL[i, :] = L[i-1] @ LLL[i-1, :]
            LLL[i, i] = D[i]
        LLL = LLL.swapaxes(1, 2).reshape(n*T, p*T) # (nT, pT)
        # -> should be equivalent to U_x = LL @ DD
        # ----------------------------------------------------------------------

        # Compute q_0
        SigmaCWC = Sigma_m[0] @ C[0].T @ W_inv[0] @ C[0] # (n, n)
        q_0 = (np.eye(n) - SigmaCWC) @ self.init_state_distribution.mean

        # Compute matrices U_x, q_x such that U_x @ y + q_x = estimated states
        U_x = LL @ DD # (nT, pT)
        q_x = LL[:, :n] @ q_0 # (nT,)

        K = -RBPB_inv[:] @ transpose(B[:]) @ P[1:] @ A[:] # (T, m, n)
        KK = sparse.block_diag(K)

        U = KK @ U_x # (mT, pT)
        q = KK @ q_x # (mT,)

        # Store in cache
        U.flags.writeable, q.flags.writeable = False, False
        self.__U, self.__q = U, q

        # Store `U_t_tau` and `q_t` for `HistoryAffineController` compatibility
        self.__U_t_tau = U.reshape(T, m, T, p).swapaxes(1, 2)
        self.__q_t = q.reshape(T, m)

    @for_finite_horizon_controllers_only
    def to_history_affine_controller(self) -> HistoryAffineController:
        """
        Convert the LQG controller to a history affine controller.
        """
        U, q = self.batch_Uq
        controller = HistoryAffineController.from_batch_representation(
            U, q, self.system.T
        )
        return controller

    @for_finite_horizon_controllers_only
    def compute_estimator_covariance_matrices(self) -> tuple[NDArray, NDArray]:

        # System dimensions and matrices
        n, m, p, T = self.system.dim
        A_t, C_t = self.system.A_t, self.system.C_t
        v_t_cov, w_t_cov = self.system.v_t_cov, self.system.w_t_cov

        # Prior and posterior covariance matrices
        P_p = np.zeros((T + 1, n, n))
        P_m = np.zeros((T, n, n))
        P_p[0] = self.init_state_distribution.cov

        # Kalman filter iterations
        for t in range(0, T):
            # Measurement update: P_m
            _, P_m[t] = kf.measurement_update(
                None, P_p[t], None, C_t(t), w_t_cov(t)
            )

            # Prior update: P_p
            _, P_p[t+1] = kf.prior_update(
                None, P_m[t], A_t(t), None, v_t_cov(t)
            )

        return P_p, P_m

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
        are computed using a recursively and numerically stable method if the
        LQG controller is "stabilizing" the system.

        Notes
        -----
        If the disturbances x, v, w have non-zero mean, the numerical stability
        of the computation is not guaranteed.

        The provided system and then system on which the LQG controller is based
        can differ, but the system must be compatible with the LQG controller
        (i.e., it must have the same dimensions).

        Parameters
        ----------
        system: `LinearSystem`
            The linear system for which the useful matrices are computed.

        Returns
        -------
        UCL: `NDArray(mT, n)`
            U^eta @ C @ L matrix,
        UCG: `NDArray(mT, nT)`
            U^eta @ C @ G matrix,
        U_eta: `NDArray(mT, pT)`
            purified output control gain matrix U^eta,
        HUC_I_L: `NDArray(n(T+1), n)`
            (H @ U^eta @ C + I) @ L matrix,
        HUC_I_G: `NDArray(n(T+1), nT)`
            (H @ U^eta @ C + I) @ G matrix,
        HU: `NDArray(n(T+1), pT)`
            H @ U^eta matrix.

        Cache
        -----
        If the `system._cache_ABCQR_key` is the same as the previous call, the
        function will return the cached values of the matrices.
        """
        # Retrieve from cache if available
        # -> verify if the `system` dynamics and observation model are the same
        if hasattr(self, "_LQGZeroMeanController__useful_matrices_cache") and \
           hasattr(self, "_LQGZeroMeanController__useful_matrices_system_key") \
           and self.__useful_matrices_system_key == system._cache_ABCQR_key:
            return self.__useful_matrices_cache

        # Compute matrices
        useful_matrices = \
            self._compute_analytical_expected_cost_useful_matrices(system)

        # Store in cache
        self.__useful_matrices_system_key = system._cache_ABCQR_key
        self.__useful_matrices_cache = useful_matrices

        return useful_matrices

    def _compute_analytical_expected_cost_useful_matrices(
            self,
            system: LinearSystem,
        ) -> tuple[tuple[NDArray, NDArray, NDArray],
                   tuple[NDArray, NDArray, NDArray]]:

        if not isinstance(system, LinearZeroMeanGaussianSystem):
            raise ValueError(
                "The system must be a `LinearZeroMeanGaussianSystem`."
            )
        if not system.dim == self.system.dim:
            raise ValueError(
                "The system dimensions must match the ones of the LQG " +
                "controller's system."
            )

        # Provided system and LQG system matrices
        n, m, p, T = system.dim
        A_t, A_t_lqg = system.A_t, self.system.A_t
        B_t, B_t_lqg = system.B_t, self.system.B_t
        C_t, C_t_lqg = system.C_t, self.system.C_t

        # The measurement noise of the LQG controller, i.e., the one of the
        # system on which the LQG controller is based.
        w_t_cov_lqg = self.system.w_t_cov # (T, p, p)
        W_t_inv_lqg = lambda t: sp.linalg.pinvh(w_t_cov_lqg(t))

        # LQR gain
        F = self.lqr_controller.F_t # carefull F_t is not precomputed (TODO)

        # Kalman filter covariance matrices
        # Note: uses the process and measurement noise of the LQG system
        P_p, P_m = self.compute_estimator_covariance_matrices()

        # State and input trajectories
        x = np.zeros((T+1, n, n, 1)) # (T+1, n, n, 1)
        u = np.zeros((T, n, m, 1))   # (T, n, m, 1)

        x[0, :, :, 0] = np.eye(n)

        # Prior state estimate
        x_p = np.zeros((n, n, 1))

        # Simulate trajectories
        for t in range(T):

            # Observations
            y_t = C_t(t) @ x[t]                                      # (n, p, 1)

            # Measurement update
            err = y_t - C_t_lqg(t) @ x_p  # (n, p, 1)
            x_m = x_p + P_m[t] @ C_t_lqg(t).T @ W_t_inv_lqg(t) @ err # (n, n, 1)

            # Control input
            u[t] = F(t) @ x_m                                        # (n, m, 1)

            # Dynamics
            x[t+1] = A_t(t) @ x[t] + B_t(t) @ u[t]                   # (n, n, 1)

            # Prior update
            x_p = A_t_lqg(t) @ x_m + B_t_lqg(t) @ u[t]               # (n, n, 1)

        # Batch matrices (H @ U^(eta) @ C + I) @ L and U^(eta) @ C @ L
        HUC_I_L = x.transpose(0, 2, 1, 3).reshape((n*(T+1), n))    # (n(T+1), n)
        UCL = u.transpose(0, 2, 1, 3).reshape((m*T, n))                # (mT, n)

        # State and input trajectories
        x = np.zeros((T+1, n, T, n, 1))
        u = np.zeros((T, n, T, m, 1))

        # Prior state estimate
        x_p = np.zeros((n, T, n, 1))

        # Simulate trajectories
        for t in range(T):

            # Observations
            y_t = C_t(t) @ x[t]                                   # (n, T, n, 1)

            # Measurement update
            err = y_t - C_t_lqg(t) @ x_p                          # (n, T, n, 1)
            x_m = x_p + P_m[t] @ C_t_lqg(t).T @ W_t_inv_lqg(t) @ err
                                                                  # (n, T, n, 1)

            # Control input
            u[t] = F(t) @ x_m                                     # (n, T, m, 1)

            # Dynamics with specific measurement noise w_t
            v_t = np.zeros((n, T, n, 1))                          # (n, T, n, 1)
            v_t[:, t, :, 0] = np.eye(n)
            x[t+1] = A_t(t) @ x[t] + B_t(t) @ u[t] + v_t          # (n, T, n, 1)

            # Prior update
            x_p = A_t_lqg(t) @ x_m + B_t_lqg(t) @ u[t]            # (n, T, n, 1)

        # Batch matrices (H @ U^(eta) + I) @ G and U^(eta) @ C @ G
        HUC_I_G = x.transpose(0, 3, 2, 1, 4).reshape((n*(T+1), n*T))
        UCG = u.transpose(0, 3, 2, 1, 4).reshape((m*T, n*T))          # (mT, nT)

        # State and input trajectories
        x = np.zeros((T+1, p, T, n, 1))
        u = np.zeros((T, p, T, m, 1))

        # Prior state estimate
        x_p = np.zeros((p, T, n, 1))

        # Simulate trajectories
        for t in range(T):

            # Build observation with specific measurement noise w_t
            w_t = np.zeros((p, T, p, 1))                          # (p, T, p, 1)
            w_t[:, t, :, 0] = np.eye(p)
            y_t = C_t(t) @ x[t] + w_t                             # (p, T, p, 1)

            # Measurement update
            err = y_t - C_t_lqg(t) @ x_p                          # (p, T, n, 1)
            x_m = x_p + P_m[t] @ C_t_lqg(t).T @ W_t_inv_lqg(t) @ err
                                                                  # (p, T, n, 1)

            # Control input
            u[t] = F(t) @ x_m                                     # (p, T, m, 1)

            # Dynamics
            x[t+1] = A_t(t) @ x[t] + B_t(t) @ u[t]                # (p, T, n, 1)

            # Prior update
            x_p = A_t_lqg(t) @ x_m + B_t_lqg(t) @ u[t]            # (p, T, n, 1)

        # Batch matrices H @ U^(eta) and U^(eta)
        HU = x.transpose(0, 3, 2, 1, 4).reshape((n*(T+1), p*T))   # (n(T+1), pT)
        U_eta = u.transpose(0, 3, 2, 1, 4).reshape((m*T, p*T))        # (mT, pT)

        if any(np.abs(x).max() > 1e100 or np.isnan(x).any()
               for x in (UCL, UCG, U_eta, HUC_I_L, HUC_I_G, HU)):
            raise ValueError(
                "Numerical instability detected in expected cost matrices."
            )

        return (UCL, UCG, U_eta), (HUC_I_L, HUC_I_G, HU)

    @for_finite_horizon_controllers_only
    def analytical_expected_cost(
            self,
            system: Optional[LinearSystem] = None,
            init_state_distribution: Optional[NDArray | Distribution] = None,
            mode: Literal["dp", "dp_alpha", "batch_via_affine"] = "dp"
        ) -> float:
        """
        Compute the expected cost for the associated linear zero-mean Gaussian
        system when using the LQG controller.

        Optional Inputs:
        - mode: `str` computation mode, can be one of:
                - "dp": dynamic programming.
                - "dp_alpha": dynamic programming using the alphas variables.
                - "batch_via_affine": via `HistoryAffineController` analytical
                                      cost expression that uses batch matrices.
                Default is "dp".

        Returns:
            J: `float` the expected cost.
        """
        if system is not None and system is not self.system:
            raise ValueError(
                "The system provided does not match the one used in the " +
                "controller."
            )
        if init_state_distribution is not None and \
           init_state_distribution is not self.init_state_distribution:
           raise ValueError(
                "The initial state distribution provided does not match " +
                "the one used in the controller."
            )

        if mode == "dp":
            return self._analytical_expected_cost_dynamic_programming()
        elif mode == "dp_alpha":
            return self._analytical_expected_cost_with_alphas()
        elif mode == "batch_via_affine":
            return self._analytical_expected_cost_through_affine_controller()
        else:
            raise NotImplementedError(
                f"The computation mode `{mode}` is not recognized."
            )

    @for_finite_horizon_controllers_only
    def _analytical_expected_cost_dynamic_programming(self) -> float:
        """
        Compute the expected cost using dynamic programming.
        """

        if not np.all(np.linalg.det(self.system.w_t_cov_array()) > 1e-15):
            raise NotImplementedError(
                "Analytical expected cost is only supported when the " + \
                "covariance matrices of the measurement noise `w_t` " + \
                "are all positive definite."
            )

        # Access system information
        T = self.system.T
        Q_t = self.system.Q_t

        # Compute the estimator covariance matrices
        Sigma_p, Sigma_m = self.compute_estimator_covariance_matrices()

        # Access the LQR controller matrices
        P_t = self.lqr_controller.P_t

        # Compute the expected cost
        mu_0 = self.init_state_distribution.mean
        J = mu_0 @ P_t(0) @ mu_0
        for t in range(0, T):
            J += np.trace(Q_t(t) @ Sigma_m[t])
            J += np.trace(P_t(t) @ (Sigma_p[t] - Sigma_m[t]))
        J += np.trace(P_t(T) @ Sigma_p[T])

        return float(J)

    @for_finite_horizon_controllers_only
    def _analytical_expected_cost_through_affine_controller(self) -> float:
        # Employ the analytical cost expression of `HistoryAffineController` and
        # `LinearZeroMeanGaussianSystem`
        J = super().analytical_expected_cost(
            self.system, self.init_state_distribution
        )
        return J

    @for_finite_horizon_controllers_only
    def _analytical_expected_cost_with_alphas(self) -> float:
        """
        Compute the expected cost using the recursive `alpha_t` or `q_t`
        variables.

        Note: this method is mainly used for testing and comparing approaches.
        """
        # System matrices
        n, m, p, T = self.system.dim
        A_t, B_t, C_t = self.system.A_t, self.system.B_t, self.system.C_t
        Q_t, P, R_t = self.system.Q_t, self.system.P, self.system.R_t
        v_t_cov, w_t_cov = self.system.v_t_cov, self.system.w_t_cov
        P_t = self.lqr_controller.P_t

        # Extend the measurement disturbances to timestep T.
        # - The covariance of the # disturbance `w_T` can be arbritrarily chosen
        #   and is here random.
        # - The measurement matrix `C_T` can also be chosen arbitrarily and is
        #   here random.
        C_T = np.random.randn(p*n).reshape(p, n)
        def C_t_extended(t: Timestep) -> NDArray:
            return C_t(t) if t < T else C_T

        L_w_T_cov = np.random.randn(p*p).reshape(p, p)
        w_T_cov = L_w_T_cov @ L_w_T_cov.T
        def cov_w_t_extended(t: Timestep) -> NDArray:
            return w_t_cov(t) if t < T else w_T_cov

        # Estimator covariance matrices
        P_p, P_m = self.compute_estimator_covariance_matrices()

        # Extend the process disturbances to timestep T.
        _, P_m_T = kf.measurement_update(
            None, P_p[T], None, C_t_extended(T), cov_w_t_extended(T)
        )
        P_m = np.concatenate((P_m, P_m_T[None, :, :]), axis=0) # (T+1, n, n)

        # Compute the alphas recursively
        alphas = np.zeros(T+1)
        alphas[T] = np.trace(P @ P_m[T])
        for t in range(T-1, -1, -1):
            alphas[t] = np.trace(Q_t(t) @ P_m[t])
            alphas[t] += np.trace(P_t(t+1) @ (P_p[t+1] - P_m[t+1]))
            alphas[t] += alphas[t+1]

        # Verification with \alpha_{T-1} to assert that `w_t` is arbitrary
        alpha_T_minus_1 = np.trace(Q_t(T-1) @ P_m[T-1]) + \
                          np.trace(P_t(T) @ P_p[T])
        np.testing.assert_almost_equal(alphas[T-1], alpha_T_minus_1)

        # Second approach to compute the alphas
        alphas_test = np.zeros(T+1)
        alphas_test[T] = np.trace(P @ P_m[T])
        for t in range(T-1, -1, -1):
            alphas_test[t] = np.trace(Q_t(t) @ P_m[t])
            C, cov_w = C_t_extended(t+1), cov_w_t_extended(t+1)
            D = P_m[t+1] @ C.T @ np.linalg.inv(cov_w)
            sigma_y = C @ P_p[t+1] @ C.T + cov_w
            alphas_test[t] += np.trace(D.T @ P_t(t+1) @ D @ sigma_y)
            alphas_test[t] += alphas_test[t+1]

        # Check that the two approaches are equivalent
        np.testing.assert_almost_equal(alphas, alphas_test)

        # First solution: split into "LQR" and "estimation" parts
        # Compute the expected cost for the "LQR" part
        mu_0 = self.init_state_distribution.mean[:, None]
        J_lqr = (mu_0.T @ P_t(0) @ mu_0).item()
        J_lqr += np.trace(P_t(0) @ self.init_state_distribution.cov)
        for t in range(0, T):
            J_lqr += np.trace(P_t(t+1) @ v_t_cov(t))

        # Compute the expected cost for the "estimation" part
        J_est = 0
        for t in range(0, T):
            J_est += np.trace((Q_t(t) - P_t(t)) @ P_m[t])
            J_est += np.trace(A_t(t).T @ P_t(t+1) @ A_t(t) @ P_m[t])

        # Sum the two parts
        J_1 = J_lqr + J_est

        # Second solution: big sum
        J_2 = (mu_0.T @ P_t(0) @ mu_0).item()
        for t in range(0, T):
            J_2 += np.trace(Q_t(t) @ P_m[t])
        J_2 += np.trace(P @ P_m[T]) # recall that Q_T = P

        for t in range(0, T+1):
            J_2 += np.trace(P_t(t) @ (P_p[t] - P_m[t]))

        # Third solution: use the alphas
        D_0 = P_m[0] @ C_t(0).T @ np.linalg.inv(w_t_cov(0))
        sigma_y = C_t(0) @ P_p[0] @ C_t(0).T + w_t_cov(0)
        J_3 = (mu_0.T @ P_t(0) @ mu_0).item()
        J_3 += np.trace(D_0.T @ P_t(0) @ D_0 @ sigma_y)
        J_3 += alphas[0]

        # Check that the three solutions are equivalent
        assert abs(J_1 - J_2) / max(J_1, 1e-8) < 1e-6
        assert abs(J_1 - J_3) / max(J_1, 1e-8) < 1e-6

        return J_1
