# Typing
from typing import Callable, cast, Optional, Sequence

# NumPy
import numpy as np
from numpy.typing import NDArray

# DR-LQG
from drlqg import Timestep
from drlqg.distributions import Normal
from drlqg.systems import LinearGaussianSystem
from drlqg.controllers import Controller, HistoryAffineController, \
    LQGController
from drlqg.disturbances import NormalDisturbance, DisturbancesXVW, \
    NormalDisturbancesXVW
from drlqg.game.game import DRGame

# Utils
from alutils import get_logger
logger = get_logger(__name__)


class DRAffineGaussianGame(DRGame):
    """
    Distributionally robust game with affine policies and Gaussian
    disturbances.

    Assumptions:
        1. The system is a finite-horizon `LinearGaussianSystem`.
        2. The policies are restricted to affine controllers.
        3. The initial-state, process, and measurement disturbances are
           restricted to Gaussian distributions.
    """

    def __init__(
            self,
            system: LinearGaussianSystem,
            *,
            x_reference: Optional[Normal] = None,
            v_t_reference: Optional[Callable[[Timestep], Normal] | \
                                    NormalDisturbance] = None,
            w_t_reference: Optional[Callable[[Timestep], Normal] | \
                                    NormalDisturbance] = None,
            xvw_reference: Optional[NormalDisturbancesXVW],
            r_x_bound: float,
            r_v_t_bound: Callable[[Timestep], float],
            r_w_t_bound: Callable[[Timestep], float],
        ) -> None:
        """
        Initializes the affine Gaussian game.

        Args:
            system: Finite-horizon `LinearGaussianSystem` to control.
            r_x_bound: `float` Wasserstein radius of the initial state.
            r_v_t_bound: Function mapping a timestep to the `float`
                         Wasserstein radius of the process disturbance.
            r_w_t_bound: Function mapping a timestep to the `float`
                         Wasserstein radius of the measurement disturbance.

        Partially Required Args:
            x_reference: `Normal` reference distribution of the initial state.
            v_t_reference: Process-disturbance reference distributions, given
                           as a `NormalDisturbance` or a function of time.
            w_t_reference: Measurement-disturbance reference distributions,
                           given as a `NormalDisturbance` or a function of time.
            xvw_reference: `NormalDisturbancesXVW` containing all three
                           reference disturbances.

        Note:
            1. The process and measurement distributions of the `system` are
               irrelevant.
            2. The current and initial states of the `system` are irrelevant.
        """
        if xvw_reference is None:
            if x_reference is None or v_t_reference is None or \
               w_t_reference is None:
                raise ValueError(
                    "Either `xvw_reference` or the individual `x_reference`, "
                    "`v_t_reference`, and `w_t_reference` arguments must be "
                    "provided, but not both."
                )

            if not isinstance(v_t_reference, NormalDisturbance):
                v_t_reference = NormalDisturbance(v_t_reference, system.T)

            if not isinstance(w_t_reference, NormalDisturbance):
                w_t_reference = NormalDisturbance(w_t_reference, system.T)

            xvw_reference = NormalDisturbancesXVW(
                x=x_reference,
                v_t=v_t_reference,
                w_t=w_t_reference,
                T=system.T
            )

        if xvw_reference is not None and \
           any([x_reference is not None, v_t_reference is not None,
                w_t_reference is not None]):
            raise ValueError(
                "Either `xvw_reference` or the individual `x_reference`, "
                "`v_t_reference`, and `w_t_reference` arguments must be "
                "provided, but not both."
            )

        if not isinstance(xvw_reference, NormalDisturbancesXVW):
            raise TypeError(
                "The reference disturbances must be a `NormalDisturbancesXVW`."
            )

        super().__init__(
            system=system,
            xvw_reference=xvw_reference,
            r_x_bound=r_x_bound,
            r_v_t_bound=r_v_t_bound,
            r_w_t_bound=r_w_t_bound,
        )

    # Properties
    @property
    def system(self) -> LinearGaussianSystem:
        """
        `LinearGaussianSystem`: the controlled system of the game.
        """
        return cast(LinearGaussianSystem, super().system)

    @property
    def xvw_reference(self) -> NormalDisturbancesXVW:
        """
        `NormalDisturbancesXVW`: the Gaussian reference disturbances of the
        game.
        """
        return cast(NormalDisturbancesXVW, super().xvw_reference)

    @property
    def x_reference(self) -> Normal:
        """
        `Normal`: the reference distribution of the state.
        """
        return cast(Normal, super().x_reference)

    @property
    def v_t_reference(self) -> NormalDisturbance:
        """
        `NormalDisturbance`: the reference distribution of the process
        disturbance `v_t`.
        """
        return cast(NormalDisturbance, super().v_t_reference)

    @property
    def w_t_reference(self) -> NormalDisturbance:
        """
        `NormalDisturbance`: the reference distribution of the measurement
        disturbance `w_t`.
        """
        return cast(NormalDisturbance, super().w_t_reference)

    def check_policy_assumptions(self, policy: Controller) \
        -> HistoryAffineController:
        """
        Verify that the policy is an affine controller.

        Args:
            policy: `Controller` to verify.

        Returns:
            policy: The verified `HistoryAffineController` instance.
        """
        if not isinstance(policy, HistoryAffineController):
            raise ValueError(
                "The policy must be an affine controller, i.e., a "
                "`HistoryAffineController`."
            )
        return policy

    def check_disturbances_assumptions(
            self,
            disturbances_xvw: DisturbancesXVW,
        ) -> NormalDisturbancesXVW:
        """
        Verify that the disturbances are `Normal` distributions.

        Args:
            disturbances_xvw: `DisturbancesXVW` to verify.

        Returns:
            disturbances_xvw: The verified `NormalDisturbancesXVW` instance.
        """
        super().check_disturbances_assumptions(disturbances_xvw)
        if not isinstance(disturbances_xvw, NormalDisturbancesXVW):
            raise ValueError(
                "The disturbances are assumed to be `Normal` "
                "distributions."
            )
        return disturbances_xvw

    def policy_distance(
            self,
            policy_1: Controller,
            policy_2: Controller
        ) -> float:
        """
        Compute the distance between two affine policies.

        Args:
            policy_1: First `Controller` to compare.
            policy_2: Second `Controller` to compare.

        Returns:
            distance: Sum of the matrix norms of the policies' linear and
                      affine terms.
        """
        # Policy assumptions: affine controller
        policy_1 = self.check_policy_assumptions(policy_1)
        policy_2 = self.check_policy_assumptions(policy_2)

        U_1, q_1 = policy_1.U, policy_1.q
        U_2, q_2 = policy_2.U, policy_2.q
        return float(np.linalg.norm(U_1 - U_2) + np.linalg.norm(q_1 - q_2))

    def disturbance_distance(
            self,
            disturbances_xvw_1: DisturbancesXVW,
            disturbances_xvw_2: DisturbancesXVW,
        ) -> float:
        """
        Compute the distance between two sets of Gaussian disturbances.

        Args:
            disturbances_xvw_1: First `DisturbancesXVW` instance to compare.
            disturbances_xvw_2: Second `DisturbancesXVW` instance to compare.

        Returns:
            distance: Sum of the matrix norms of the mean and covariance
                      differences for all disturbances.
        """
        x_1, v_t_1, w_t_1 = \
            self.check_disturbances_assumptions(disturbances_xvw_1).unpack()
        x_2, v_t_2, w_t_2 = \
            self.check_disturbances_assumptions(disturbances_xvw_2).unpack()

        return float(
            np.linalg.norm(x_1.mean - x_2.mean) +
            np.linalg.norm(x_1.cov - x_2.cov) +
            np.linalg.norm(v_t_1.mean_array() - v_t_2.mean_array()) +
            np.linalg.norm(v_t_1.cov_array() - v_t_2.cov_array()) +
            np.linalg.norm(w_t_1.mean_array() - w_t_2.mean_array()) +
            np.linalg.norm(w_t_1.cov_array() - w_t_2.cov_array())
        )

    def compute_policy_P_matrices(
            self,
            policy: HistoryAffineController
        ) -> tuple[NDArray, NDArray, NDArray]:
        """
        Compute the matrices `P_x`, `P_v` and `P_w` associated to the policy
        which are used to compute the expected cost of a linear system under the
        policy.

        Args:
            policy: `HistoryAffineController` policy.

        Returns:
            P_x: `NDArray(n, n)` for the initial state.
            P_v: `NDArray(nT, nT)` for the process disturbances.
            P_w: `NDArray(pT, pT)` for the measurement
                 disturbances.
        """
        P_x, P_v, P_w = policy.expected_cost_P_matrices(self.system)
        return P_x, P_v, P_w

    def compute_policy_P_diag_matrices(
            self,
            policy: HistoryAffineController
        ) -> tuple[NDArray, NDArray, NDArray]:
        """
        Compute the matrices `P_x`, `P_v` and `P_w` associated to the policy
        which are used to compute the expected cost of a linear system under the
        policy. The diagonal submatrices of `P_v` and `P_w` are extracted and
        returned in a convenient form.

        Args:
            policy: `HistoryAffineController` policy.

        Returns:
            P_x: `NDArray(n, n)` for the initial state.
            P_v: `NDArray(T, n, n)` containing the diagonal
                 process-disturbance blocks.
            P_w: `NDArray(T, p, p)` containing the diagonal
                 measurement-disturbance blocks.
        """
        n, _, p, T = self.system.dim

        P_x, P_v, P_w = policy.expected_cost_P_matrices(self.system)

        # Extract diagonal submatrices
        P_v = P_v.reshape(T, n, T, n).swapaxes(1, 2)  # (T, T, n, n)
        P_w = P_w.reshape(T, p, T, p).swapaxes(1, 2)  # (T, T, p, p)
        P_v = P_v[np.arange(T), np.arange(T), :, :]  # (T, n, n)
        P_w = P_w[np.arange(T), np.arange(T), :, :]  # (T, p, p)
        return P_x, P_v, P_w

    def best_policy_responses_to_disturbances(
            self, disturbances_xvw: DisturbancesXVW
        ) -> Sequence[HistoryAffineController]:
        """
        Compute a best-response affine policy to Gaussian disturbances.

        Args:
            disturbances_xvw: Gaussian `DisturbancesXVW` against which to
                              compute a best response.

        Returns:
            policies: Singleton sequence containing the best-response
                      `LQGController`.

        Notes:
            1. The returned policy is an `LQGController`.
            2. A best response is not necessarily unique; this method returns
               one best response.
        """
        # Verify assumptions: Gaussian disturbances
        x, v_t, w_t = \
            self.check_disturbances_assumptions(disturbances_xvw).unpack()

        # Build Linear Gaussian System
        system = LinearGaussianSystem.copy_with_disturbances(
            self.system,
            v_t=v_t,
            w_t=w_t,
        )

        # Build LQG controller
        # For efficiency avoid recomputing the LQR gain in the LQG since fixed;
        # only the Kalman filter needs to be recomputed (TODO).
        lqg = LQGController(system, x)

        # Return one best response (singleton)
        return [lqg]
