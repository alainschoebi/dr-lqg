from __future__ import annotations

# Typing
from typing import Optional, Literal, cast

# NumPy
import numpy as np
from numpy.typing import NDArray

# DR-LQG
from drlqg import Matrix, Vector
from drlqg.systems import LinearGaussianSystem, LinearZeroMeanGaussianSystem, \
    LTIGaussianSystem, LTIZeroMeanGaussianSystem, LinearSystem
from drlqg.controllers.controller import Controller
from drlqg.controllers.lqg_zero_mean import LQGZeroMeanController
from drlqg.controllers.history_affine_controller import HistoryAffineController
from drlqg.controllers.utils import for_finite_horizon_controllers_only
from drlqg.distributions import Distribution, Normal

# Utils
from alutils import get_logger
logger = get_logger(__name__)
class LQGController(HistoryAffineController):
    """
    Linear Quadratic Gaussian (LQG) controller for linear time-varying systems
    with potentially non-zero-mean Gaussian disturbances.

    If the system has non-zero-mean disturbances, the constructor will augment
    the system to get rid of the non-zero-mean disturbances. The augmented
    system will thus be a `LinearZeroMeanGaussianSystem` which can be controlled
    via a classical `LQGZeroMeanController`.
    """

    def __init__(
            self,
            system: LinearGaussianSystem,
            init_state_distribution: Normal,
            force_augmentation: bool = False,
        ):
        """
        Inputs
        - system:                  `LinearGaussianSystem` system.
        - init_state_distribution: `Normal` initial state distribution of the
                                   system.

        Optional Inputs
        - force_augmentation: `bool` whether or not to force the augmentation of
                              the system even if it has zero-mean disturbances
                              already, i.e., it is a
                              `LinearZeroMeanGaussianSystem`. Default is `False`.
        """
        # Note: the constructor of `HistoryAffineController` is not being
        #       called on purpose, as we only want to set the `U` and `q`
        #       if they are needed. The properties `U`, `U_t_tau`, `q`,
        #       `q_t_tau` are overridden in this class. The `_control_input`
        #       and `analytical_expected_cost`` methods are also overridden.
        Controller.__init__(self, time_horizon=system.time_horizon)

        # Verify input
        if not isinstance(system, LinearGaussianSystem):
            raise ValueError(
                "The `LQGController` is only compatible with " +
                "`LinearGaussianSystem` systems."
            )
        if not isinstance(init_state_distribution, Normal):
            raise ValueError("Initial state estimate must be a Normal " +
                             "distribution.")
        init_state_distribution = \
            init_state_distribution.to_ndarray_distribution(ndarray_ok=True)
        if not init_state_distribution.dim == system.n:
            raise ValueError(
                "Initial state estimate distribution must have dimension `n`."
            )
        if not isinstance(system, LinearZeroMeanGaussianSystem) and \
           system.is_infinite_horizon:
            raise NotImplementedError(
                "The LQG controller is not implemented for infinite horizon " +
                "systems with non-zero mean disturbances. One first needs to " +
                "investigate the DARE."
            )

        # Augment the system if the disturbances are not zero-mean Gaussian or
        # if `force_augmentation` is set to True.
        self.__augmented = not isinstance(system, LinearZeroMeanGaussianSystem)
        self.__augmented = self.__augmented or force_augmentation
        if not self.augmented:
            augmented_system = cast(LinearZeroMeanGaussianSystem, system)
            augmented_init_state_distribution = init_state_distribution
        else:
            augmented_system = \
                LQGController._augment_non_zero_mean_system(system)
            augmented_init_state_distribution = Normal(
                np.append(init_state_distribution.loc, 1),
                np.pad(init_state_distribution.cov, ((0,1), (0,1)))
            )

        self.__augmented_lqg_controller = LQGZeroMeanController(
            augmented_system, augmented_init_state_distribution
        )

        # Save original system and init state distribution
        self.__system = system
        self.__init_state_distribution = init_state_distribution

        # Batch matrices
        self.__U, self.__q = None, None
        self.__U_t_tau, self.__q_t = None, None

    def reset(self) -> None:
        super().reset()
        self.augmented_lqg_controller.reset()

    @staticmethod
    def _augment_non_zero_mean_system(
        system: LinearGaussianSystem | LTIGaussianSystem
        ) -> LinearZeroMeanGaussianSystem:

        # Build augmented matrices A_t, B_t, C_t, Q_t, P, R_t respectively as:
        # [A_t v_t_mean]   [B_t]  [C_t 0]  [Q_t 0], [P 0]  R_t
        # [  0        1],  [  0],        , [  0 0], [0 0],    .

        # Pad 2D matrix with zeros around the right and bottom edge
        def pad(x: NDArray) -> NDArray:
            return np.pad(x, ((0, 1), (0, 1)))

        n, m, p, T = system.dim
        def augmented_A_t(t):
            v_t_mean_1 = np.append(system.v_t_mean(t), 1)[:, None]
            A_t_0 = np.r_[system.A_t(t), np.zeros((1, n))]
            return np.c_[A_t_0, v_t_mean_1]
        augmented_B_t = lambda t: np.r_[system.B_t(t), np.zeros((1, m))]
        augmented_C_t = lambda t: np.c_[system.C_t(t), np.zeros((p, 1))]
        augmented_Q_t = lambda t: pad(system.Q_t(t))
        augmented_P = None if system.P is None else pad(system.P)
        augmented_R_t = system.R_t
        augmented_v_t_cov = lambda t: pad(system.v_t_cov(t))
        augmented_w_t_cov = system.w_t_cov

        # Construct the augmented system
        if isinstance(system, LTIGaussianSystem):
            return LTIZeroMeanGaussianSystem(
                A=augmented_A_t(0), B=augmented_B_t(0), C=augmented_C_t(0),
                Q=augmented_Q_t(0), P=augmented_P, R=augmented_R_t(0),
                v_cov=augmented_v_t_cov(0), w_cov=augmented_w_t_cov(0),
                time_horizon=system.time_horizon
            )
        elif isinstance(system, LinearGaussianSystem):
            return LinearZeroMeanGaussianSystem(
                A_t=augmented_A_t, B_t=augmented_B_t, C_t=augmented_C_t,
                Q_t=augmented_Q_t, P=augmented_P, R_t=augmented_R_t,
                v_t_cov=augmented_v_t_cov, w_t_cov=augmented_w_t_cov,
                time_horizon=system.time_horizon
            )
        else:
            raise ValueError(
                "The system provided is not compatible with the LQG " +
                "controller."
            )

    def _control_input(self, observation: NDArray) -> NDArray:
        if not self.augmented:
            return self.augmented_lqg_controller(observation)

        # Construct corresponding observation of the augmented system
        t = self.timestep
        augmented_observation = observation - self.system.w_t_mean(t)

        # Call and update the associated LQG controller for the augmented system
        u_t = self.augmented_lqg_controller(augmented_observation)
        return u_t

    # Properties
    @property
    def system(self) -> LinearGaussianSystem:
        """ `LinearGaussianSystem` associated with the controller. """
        return self.__system

    @property
    def init_state_distribution(self) -> Normal:
        """ `Normal` initial state distribution of the associated system. """
        return self.__init_state_distribution

    @property
    def augmented(self) -> bool:
        """
        `bool` whether or not the system was augmented to get rid of the
        non-zero mean disturbances.
        """
        return self.__augmented

    @property
    def augmented_lqg_controller(self) -> LQGZeroMeanController:
        """
        `LQGZeroMeanController` associated to the augmented system with
        zero-mean disturbances.
        """
        return self.__augmented_lqg_controller

    @property
    def augmented_system(self) -> LinearZeroMeanGaussianSystem | \
                                  LTIZeroMeanGaussianSystem:
        """
        `LinearZeroMeanGaussianSystem` or `LTIZeroMeanGaussianSystem` augmented
        system with zero-mean disturbances.
        """
        return self.augmented_lqg_controller.system

    @property
    def augmented_init_state_distribution(self) -> Normal:
        """
        `Normal` initial state distribution of the associated augmented system.
        """
        return self.augmented_lqg_controller.init_state_distribution

    # Override properties from `HistoryAffineController`
    @property
    @for_finite_horizon_controllers_only
    def U_t_tau(self) -> NDArray:
        if self.__U_t_tau is None:
            self._compute_batch_Uq()
        return cast(np.ndarray, self.__U_t_tau)

    @property
    @for_finite_horizon_controllers_only
    def q_t(self) -> NDArray:
        if self.__q_t is None:
            self._compute_batch_Uq()
        return cast(np.ndarray, self.__q_t)

    @property
    @for_finite_horizon_controllers_only
    def U(self) -> NDArray:
        """ `NDArray(mT, pT)` batch matrix `U` such that `u = U @ y + q`. """
        return cast(np.ndarray, self.batch_Uq[0])

    @property
    @for_finite_horizon_controllers_only
    def q(self) -> NDArray:
        """ `NDArray(mT,)` batch vector `q` such that `u = U @ y + q`. """
        return cast(np.ndarray, self.batch_Uq[1])

    # Batch representation
    @property
    @for_finite_horizon_controllers_only
    def batch_Uq(self) -> tuple[Matrix, Vector]:
        """
        Compute matrices `U`, `q` such that u = U @ y + q, where:
            u = (u_0, u_1, ..., u_{T-1}) in R^{mT},
            y = (y_0, y_1, ..., y_{T-1}) in R^{pT}.

        Returns:
        - U: `NDArray(mT, pT)` matrix.
        - q: `NDArray(mT,)` vector.
        """
        if self.__U is None or self.__q is None:
           self._compute_batch_Uq()
        return cast(np.ndarray, self.__U), cast(np.ndarray, self.__q)

    @for_finite_horizon_controllers_only
    def _compute_batch_Uq(self) -> None:
        """
        Compute the batch matrices `U` and `q` for the LQG controller.
        """
        if not self.__U is None or not self.__q is None:
            raise ValueError(
                "The batch matrices have already been computed. Use " +
                "`batch_Uq` to retrieve them."
            )

        # If the system is not augmented, we can directly use the batch matrices
        # `U`, `q`` from the `LQGZeroMeanController`.
        if not self.augmented:
            U, q = self.augmented_lqg_controller.batch_Uq
        else:
            U_augmented, q_augmented = self.augmented_lqg_controller.batch_Uq
            mu_w_t = self.system.w_t_mean_array().flatten()
            U = U_augmented
            q = q_augmented - U_augmented @ mu_w_t

        # Store in cache
        U.flags.writeable, q.flags.writeable = False, False
        self.__U, self.__q = U, q

        # Store `U_t_tau` and `q_t` for `HistoryAffineController` compatibility
        n, m, p, T = self.system.dim
        self.__U_t_tau = U.reshape(T, m, T, p).swapaxes(1, 2)
        self.__q_t = q.reshape(T, m)

    @for_finite_horizon_controllers_only
    def to_history_affine_controller(self) -> HistoryAffineController:
        """
        Convert the LQG controller to a `HistoryAffineController`.
        """
        return HistoryAffineController(self.U_t_tau, self.q_t)

    @for_finite_horizon_controllers_only
    def analytical_expected_cost(
        self,
        system: Optional[LinearSystem] = None,
        init_state_distribution: Optional[NDArray | Distribution] = None,
        *,
        mode: Literal["dp", "dp_alpha", "batch_via_affine"] = "dp"
        ) -> float:
        """
        Compute the expected cost for the associated linear Gaussian system when
        using the LQG controller.

        Optional Inputs:
        - mode: `str` computation mode, can be one of:
                - "dp": dynamic programming.
                - "dp_alpha": dynamic programming using the alphas variables.
                - "batch_via_affine": via `HistoryAffineController` analytical
                                      cost expression that also batch matrices.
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

        return self.augmented_lqg_controller.analytical_expected_cost(mode=mode)
