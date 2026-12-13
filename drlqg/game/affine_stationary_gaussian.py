from __future__ import annotations

# Typing
from typing import Optional, Callable, overload, Literal, cast, Sequence

# NumPy
import numpy as np
from numpy.typing import NDArray

# Python
from pathlib import Path

# Matplotlib
import matplotlib.pyplot as plt
from matplotlib import colors

# Plotly
from plotly import graph_objects as go

# DR-LQG
from drlqg.systems import LinearGaussianSystem
from drlqg.controllers import Controller, HistoryAffineController
from drlqg.distributions import Normal, MultivariateNormal
from drlqg.disturbances import StationaryNormalDisturbance, DisturbancesXVW, \
    StationaryNormalDisturbancesXVW, StationaryZeroMeanNormalDisturbancesXVW
from drlqg.game.stationary import DRStationaryGame
from drlqg.game.affine_gaussian import DRAffineGaussianGame
from drlqg.game.gelbrich_sdp import solve_sdp_optimization_gelbrich
from drlqg.minmax import BestResponseIterations
from drlqg.utils import OUT_FOLDER
from drlqg import visualization as vis

# Utils
from alutils import get_logger, video, RuntimeUnreachableError
from alutils.optimization import grid_search_max
from alutils.plotly import build_plotly_plot
logger = get_logger(__name__)

# Structures
StationaryNormalDisturbancesVW = tuple[MultivariateNormal, MultivariateNormal]


class DRAffineStationaryGaussianGame(DRAffineGaussianGame, DRStationaryGame):
    """
    Special case of `DRGame` where the policies are restricted to be affine
    policies and the disturbances are restricted to be Gaussian distributions.

    Assumptions:
        1. The system is a `LinearGaussianSystem`.
        2. The policies are restricted to affine policies.
        3. The initial-state, process, and measurement disturbances are
           restricted to Gaussian distributions.
        4. The reference distributions are Gaussian.
    """

    def __init__(
            self,
            system: LinearGaussianSystem,
            *,
            x_reference: Optional[Normal] = None,
            v_reference: Optional[Normal] = None,
            w_reference: Optional[Normal] = None,
            xvw_reference: Optional[StationaryNormalDisturbancesXVW] = None,
            r_x_bound: float,
            r_v_bound: float,
            r_w_bound: float,
        ):
        """
        Initializes the stationary affine Gaussian game.

        Args:
            system: `LinearGaussianSystem` to control.
            r_x_bound: `float` Wasserstein radius of the initial state.
            r_v_bound: `float` Wasserstein radius of the process disturbance.
            r_w_bound: `float` Wasserstein radius of the measurement
                       disturbance.

        Partially Required Args:
            x_reference: `Normal` reference distribution of the initial state.
            v_reference: `Normal` reference distribution of the process
                         disturbance.
            w_reference: `Normal` reference distribution of the measurement
                         disturbance.
            xvw_reference: `StationaryNormalDisturbancesXVW` containing the
                           three reference distributions.

        Note:
            1. If `xvw_reference` is omitted, all three individual reference
               distributions must be provided.
            2. The distributions of `system` are irrelevant.
            3. The current and initial states of `system` are irrelevant.
        """
        if xvw_reference is None:
            if x_reference is None or v_reference is None or \
               w_reference is None:
                raise ValueError(
                    "If `xvw_reference` is not provided, then "
                    "`x_reference`, `v_reference`, and `w_reference` "
                    "must be provided."
                )
            xvw_reference = StationaryNormalDisturbancesXVW(
                x=x_reference,
                v=v_reference,
                w=w_reference,
                T=system.T
            )

        if not isinstance(xvw_reference, StationaryNormalDisturbancesXVW):
            raise TypeError(
                "The reference disturbances must be a "
                "`StationaryNormalDisturbancesXVW` instance."
            )

        if not isinstance(system, LinearGaussianSystem):
            raise TypeError(
                "The system must be a `LinearGaussianSystem`."
            )

        DRStationaryGame.__init__(
            self,
            system=system,
            xvw_reference=xvw_reference,
            r_x_bound=r_x_bound,
            r_v_bound=r_v_bound,
            r_w_bound=r_w_bound,
        )

    @property
    def xvw_reference(self) -> StationaryNormalDisturbancesXVW:
        """
        `StationaryNormalDisturbancesXVW`: the stationary Gaussian reference
        disturbances of the game.
        """
        return cast(StationaryNormalDisturbancesXVW, super().xvw_reference)

    @property
    def v_t_reference(self) -> StationaryNormalDisturbance:
        """
        `StationaryNormalDisturbance`: the reference distribution of the process
        disturbance `v_t`.
        """
        return cast(StationaryNormalDisturbance, super().v_t_reference)

    @property
    def w_t_reference(self) -> StationaryNormalDisturbance:
        """
        `StationaryNormalDisturbance`: the reference distribution of the
        measurement disturbance `w_t`.
        """
        return cast(StationaryNormalDisturbance, super().w_t_reference)

    @property
    def x_reference(self) -> MultivariateNormal:
        """
        `MultivariateNormal`: the reference distribution of the initial state.
        """
        return cast(MultivariateNormal, super().x_reference)

    @property
    def v_reference(self) -> MultivariateNormal:
        """
        `MultivariateNormal`: the reference distribution of the process
        disturbance.
        """
        return cast(MultivariateNormal, super().v_reference)

    @property
    def w_reference(self) -> MultivariateNormal:
        """
        `MultivariateNormal`: the reference distribution of the measurement
        disturbance.
        """
        return cast(MultivariateNormal, super().w_reference)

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
        ) -> StationaryNormalDisturbancesXVW:
        """
        Verify that the disturbances are stationary Gaussian distributions.

        Args:
            disturbances_xvw: `DisturbancesXVW` to verify.

        Returns:
            disturbances_xvw: The verified
                              `StationaryNormalDisturbancesXVW` instance.
        """
        super().check_disturbances_assumptions(disturbances_xvw)
        if not isinstance(disturbances_xvw, StationaryNormalDisturbancesXVW):
            raise TypeError(
                "The disturbances are assumed to be `Normal` distributions "
                "and stationary."
            )
        return disturbances_xvw

    def best_disturbances_responses_to_policy(
            self, policy: Controller
        ) -> Sequence[StationaryNormalDisturbancesXVW]:
        """
        Computes the best Gaussian disturbances response to an affine policy.

        Args:
            policy: `Controller` for which to compute the best responses.

        Returns:
            disturbances_xvw: `Sequence[StationaryNormalDisturbancesXVW]`
                              containing the best responses.
        """

        # Policy assumptions: affine controller
        policy = self.check_policy_assumptions(policy)

        raise NotImplementedError(
            "The best Gaussian disturbances response to an affine policy "
            "is not implemented."
        )

    def as_nonstationary_game(
            self,
        ) -> DRAffineGaussianGame:
        """
        Convert the game to a nonstationary `DRAffineGaussianGame`.

        Returns:
            game: Equivalent nonstationary `DRAffineGaussianGame`.
        """
        # Note: self.r_v_t_bound = lambda t: self.r_v_bound
        return DRAffineGaussianGame(
            system=self.system,
            xvw_reference=self.xvw_reference,
            r_x_bound=self.r_x_bound,
            r_v_t_bound=self.r_v_t_bound,
            r_w_t_bound=self.r_w_t_bound,
        )

    def _test_best_disturbances_responses_to_policy(
            self,
            policy: Controller
        ) -> None:
        """
        Explores candidate dual functions and their derivatives numerically.

        Args:
            policy: `Controller` used for the diagnostic calculations.

        Note:
            This is an experimental diagnostic that produces Matplotlib
            figures and console output.
        """
        policy = self.check_policy_assumptions(policy)

        n, m, p, T = self.dim

        (P_x, P_v, P_w), (N_xx, N_vv, N_ww), (N_xv, N_xw, N_vw), \
        (n_x, n_v, n_w), c = \
            policy._analytical_expected_cost_P_N_n_stationary_matrices(
                self.system
            )

        # Build combined matrix N and vector n
        P = np.asarray(np.block([
            [             P_x, np.zeros((n, n)), np.zeros((n, p))],
            [np.zeros((n, n)),              P_v, np.zeros((n, p))],
            [np.zeros((p, n)), np.zeros((p, n)),              P_w],
        ]))

        N = np.asarray(np.block([[  N_xx,   N_xv, N_xw],
                                 [N_xv.T,   N_vv, N_vw],
                                 [N_xw.T, N_vw.T, N_ww]])) # (2n + p, 2n + p)
        n_xvw = np.concatenate([n_x, n_v, n_w])

        mu_ref = np.concat([self.xvw_reference.x.mean,
                            self.xvw_reference.v.mean,
                            self.xvw_reference.w.mean])

        def dual(lambda_x, lambda_v, lambda_w) -> float:

            Px_lambdaI_inv = np.linalg.inv(P_x - lambda_x * np.eye(n))
            Pv_lambdaI_inv = np.linalg.inv(P_v - lambda_v * np.eye(n))
            Pw_lambdaI_inv = np.linalg.inv(P_w - lambda_w * np.eye(p))

            d = 0
            d -= lambda_x**2 * np.trace(self.x_reference.cov @ Px_lambdaI_inv)
            d -= lambda_v**2 * np.trace(self.v_reference.cov @ Pv_lambdaI_inv)
            d -= lambda_w**2 * np.trace(self.w_reference.cov @ Pw_lambdaI_inv)

            d -= lambda_x**2 * np.trace(self.x_reference.cov)
            d -= lambda_v**2 * np.trace(self.v_reference.cov)
            d -= lambda_w**2 * np.trace(self.w_reference.cov)

            Lambda = np.diag([lambda_x]*n + [lambda_v]*n + [lambda_w]*p)

            N_Lambda = N - Lambda

            assert N_Lambda.shape == (2*n + p, 2*n + p)

            n_2LambdaMu = n_xvw + 2 * Lambda @ mu_ref

            assert n_2LambdaMu.shape == (2*n + p,)

            d = 0 # !!!
            d -= 1/4 * n_2LambdaMu @ N_Lambda @ n_2LambdaMu
            d -= mu_ref @ Lambda @ mu_ref
            return float(d)


        def dual_derivative(
                lambda_x, lambda_v, lambda_w
            ) -> tuple[float, float, float]:

            Lambda = np.diag([lambda_x]*n + [lambda_v]*n + [lambda_w]*p)

            N_Lambda_inv = np.linalg.inv(N - Lambda)

            assert N_Lambda_inv.shape == (2*n + p, 2*n + p)

            n_2LambdaMu = n_xvw + 2 * Lambda @ mu_ref

            assert n_2LambdaMu.shape == (2*n + p,)

            vec = N_Lambda_inv @ n_2LambdaMu

            assert vec.shape == (2*n + p,)

            derivative_diag = np.zeros(2*n + p,)
            derivative_diag += -mu_ref * vec
            derivative_diag += -1/4 * vec**2
            derivative_diag += -mu_ref**2

            assert derivative_diag.shape == (2*n + p,)

            d_x = np.sum(derivative_diag[:n])
            d_v = np.sum(derivative_diag[n:][:n])
            d_w = np.sum(derivative_diag[n:][n:][:p])
            return d_x, d_v, d_w

        lambda_x_min = np.linalg.eigvalsh(N[:n, :n]).max()
        lambda_x_min = max(lambda_x_min, np.linalg.eigvalsh(P[:n, :n]).max())

        lambda_v_min = np.linalg.eigvalsh(N[n:n+n, n:n+n]).max()
        lambda_v_min = max(lambda_v_min, np.linalg.eigvalsh(P[n:n+n, n:n+n]).max())

        lambda_w_min = np.linalg.eigvalsh(N[n+n:, n+n:]).max()
        lambda_w_min = max(lambda_w_min, np.linalg.eigvalsh(P[n+n:, n+n:]).max())

        # to do other ones...
        def numerical_derivatives(lambda_x, lambda_v, lambda_w):
            """
            Compute the numerical derivatives of the dual function.

            Args:
                lambda_x: Initial-state Lagrange multiplier.
                lambda_v: Process-disturbance Lagrange multiplier.
                lambda_w: Measurement-disturbance Lagrange multiplier.

            Returns:
                derivatives: Numerical derivatives with respect to the three
                             multipliers.
            """
            delta = 1e-5
            d_x = (dual(lambda_x + delta, lambda_v, lambda_w) -
                   dual(lambda_x - delta, lambda_v, lambda_w)) / (2 * delta)
            d_v = (dual(lambda_x, lambda_v + delta, lambda_w) -
                   dual(lambda_x, lambda_v - delta, lambda_w)) / (2 * delta)
            d_w = (dual(lambda_x, lambda_v, lambda_w + delta) -
                   dual(lambda_x, lambda_v, lambda_w - delta)) / (2 * delta)
            return d_x, d_v, d_w

        # plot derivatives
        lambda_xs = np.linspace(lambda_x_min, max(5*lambda_x_min, 10), 200)
        lambda_vs = np.linspace(lambda_v_min, max(5*lambda_v_min, 10), 200)
        lambda_ws = np.linspace(lambda_w_min, max(5*lambda_w_min, 10), 200)
        cost_xs = []
        d_xs, d_vs, d_ws = [], [], []
        d_num_xs, d_num_vs, d_num_ws = [], [], []

        for lambda_x in lambda_xs:
            d_x, d_v, d_w = dual_derivative(lambda_x, lambda_vs[0], lambda_ws[0])
            d_xs.append(d_x)
            d_vs.append(d_v)
            d_ws.append(d_w)
            d_num_x, d_num_v, d_num_w = \
                numerical_derivatives(lambda_x, lambda_vs[0], lambda_ws[0])
            d_num_xs.append(d_num_x)
            d_num_vs.append(d_num_v)
            d_num_ws.append(d_num_w)
            cost_x = dual(lambda_x, lambda_vs[0], lambda_ws[0])
            cost_xs.append(cost_x)


        # plot with matplotlib
        plt.figure(figsize=(10, 6))
        plt.plot(lambda_xs, d_xs, label=r"$\partial_{\lambda_x} \mu^*$")
        plt.plot(
            lambda_xs, d_num_xs,
            label=r"$\partial_{\lambda_x} \mu^*$ (numerical)",
            linestyle='--'
        )
        plt.legend()
        plt.figure()
        plt.plot(lambda_xs, cost_xs, label=r"$dual$")
        plt.legend()


        plt.figure()
        plt.plot(lambda_vs, d_vs, label=r"$\partial_{\lambda_v} \mu^*$")
        plt.plot(
            lambda_vs, d_num_vs,
            label=r"$\partial_{\lambda_v} \mu^*$ (numerical)",
            linestyle='--'
        )
        plt.legend()
        plt.figure()
        plt.plot(lambda_ws, d_ws, label=r"$\partial_{\lambda_w} \mu^*$")
        plt.plot(
            lambda_ws, d_num_ws,
            label=r"$\partial_{\lambda_w} \mu^*$ (numerical)",
            linestyle='--'
        )
        plt.legend()

        print("hey")


    def verify_disturbances_optimality(
            self,
            policy: HistoryAffineController,
            disturbances_xvw: StationaryNormalDisturbancesXVW,
            rtol: float = 1e-4,
            atol: float = 1e-4,
        ) -> bool:
        """
        Checks whether the disturbances satisfy the implemented best-response
        optimality conditions for the given policy.

        Args:
            policy: `HistoryAffineController` against which to verify the
                    disturbances.
            disturbances_xvw: `StationaryNormalDisturbancesXVW` to verify.

        Optional Args:
            rtol: `float` relative comparison tolerance.
            atol: `float` absolute comparison tolerance.

        Returns:
            optimal: `bool` indicating whether the implemented optimality
                     conditions hold.

        Note:
            The characterization is incomplete when one of the policy cost
            matrices is zero.
        """
        # Disturbances assumptions: stationary Gaussian distributions
        x, v, w = self.check_disturbances_assumptions(disturbances_xvw)

        # Policy assumptions: affine controller
        self.check_policy_assumptions(policy)

        # Check disturbances
        if not self.in_ambiguity_set(disturbances_xvw):
            raise ValueError(
                "The disturbances are not in the ambiguity set of the game."
            )

        # Compute P, N, n, c matrices
        (P_x, P_v, P_w), N, n, c = \
            policy._analytical_expected_cost_block_P_N_n_stationary_matrices(
                self.system
        )

        def compute_lambda(
            P: NDArray,
            p: Normal,
            p_reference: Normal,
            r_bound: float,
        ) -> float | None:
            if r_bound == 0:
                # No optimization over this disturbance. Can be simulated by
                # setting the Lagrange multiplier to zero.
                if not p == p_reference: # (Normal equality operator)
                    raise ValueError(
                        "If the radius is zero, the disturbance must be "
                        "equal to the reference disturbance."
                    )
                return 0

            if np.linalg.eigvalsh(p_reference.cov).min() < 1e-8:
                raise ValueError(
                    "If the radius is non-zero, the reference covariance "
                    "must be positive definite."
                )

            if np.all(P == 0):
                if not np.allclose(p.cov, p_reference.cov):
                    raise ValueError(
                        "If the matrix `P` is zero, the disturbance "
                        "covariance must be equal to the reference "
                        "covariance."
                    )
                raise NotImplementedError("Not optimal (TODO)")

            mean_term = float(np.linalg.norm(p.mean - p_reference.mean)**2)
            r_with_mean = np.sqrt(r_bound**2 - mean_term)
            _, lambda_ = solve_sdp_optimization_gelbrich(
                P, p_reference.cov, r_with_mean,
                return_optimal_lagrange_multiplier=True
            )
            return lambda_

        # Compute the Lagrange multipliers lambda_x, lambda_v, lambda_w
        lambda_x = compute_lambda(P_x, x, self.x_reference, self.r_x_bound)
        lambda_v = compute_lambda(P_v, v, self.v_reference, self.r_v_bound)
        lambda_w = compute_lambda(P_w, w, self.w_reference, self.r_w_bound)
        lambdas = np.array(
            [lambda_x]*self.n + [lambda_v]*self.n + [lambda_w]*self.p
        ) # (2n + p,)

        # Implement method in disturbancesXVW (TODO)
        mus = np.concatenate([x.mean, v.mean, w.mean])
        mus_ref = np.concatenate(
            [self.x_reference.mean,
             self.v_reference.mean,
             self.w_reference.mean]
        )

        # Verify the linear optimality conditions
        eq = lambdas * (mus - mus_ref) - N @ mus - n / 2
        opt_eq_x = np.allclose(eq[:self.n], 0, rtol=rtol, atol=atol)
        opt_eq_v = np.allclose(eq[self.n:][:self.n], 0, rtol=rtol, atol=atol)
        opt_eq_w = np.allclose(eq[-self.p:], 0, rtol=rtol, atol=atol)

        # For the disturbances to be optimal, either the radius is zero, or its
        # corresponding optimality condition must hold.
        optimal = all((self.r_x_bound == 0 or opt_eq_x,
                       self.r_v_bound == 0 or opt_eq_v,
                       self.r_w_bound == 0 or opt_eq_w))

        logger.info(
            f"Disturbances optimality conditions are:\n" +
            f" - x: {eq[:self.n]} ~= 0 ? " +
            ("(not active since r_x == 0)" if self.r_x_bound == 0 else
             "" if opt_eq_x else "(failed)") + "\n" +
            f" - v: {eq[self.n:][:self.n]} ~= 0 ? " +
            ("(not active since r_v == 0)" if self.r_v_bound == 0 else
              "" if opt_eq_v else "(failed)") + "\n" +
            f" - w: {eq[-self.p:]} ~= 0 ? " +
            ("(not active since r_w == 0)" if self.r_w_bound == 0 else
              "" if opt_eq_w else "(failed)") + "\n" +
            f" => " + ("Optimal disturbances ✅." if optimal else
                "Disturbances are not optimal ❌.") + "\n"
            f"  (Note: the associated expected cost is " +
            f"{self.expected_cost(policy, disturbances_xvw):.2f}.)"
        )
        return optimal

    def compute_policy_P_stationary_matrices(
            self,
            policy: HistoryAffineController,
            force_symmetry: bool = False,
        ) -> tuple[NDArray, NDArray, NDArray]:
        """
        Compute the matrices `P_x`, `P_v` and `P_w` associated to the policy
        which are used to compute the expected cost of a linear system under the
        policy.

        Args:
            policy: `HistoryAffineController` for which to compute the matrices.

        Optional Args:
            force_symmetry: `bool` indicating whether to symmetrize the returned
                            matrices.

        Returns:
            P_x: `NDArray(n, n)` initial-state cost matrix.
            P_v: `NDArray(n, n)` process-disturbance cost matrix.
            P_w: `NDArray(p, p)` measurement-disturbance cost matrix.
        """
        P_x, P_v, P_w = policy.expected_cost_P_stationary_matrices(self.system)

        def verify_symmetry_and_psd(P: NDArray, name: str) -> NDArray:
            if not np.isclose(P, P.T, rtol=1e-5, atol=1e-5).all():
                relative_difference = np.abs((P - P.T)/(P + P.T))
                i, j = np.unravel_index(
                    np.argmax(relative_difference), relative_difference.shape
                )
                logger.warning(
                    f"The matrix `{name}` does not appear to be symmetric. "
                    f"Largest off-diagonal relative difference is "
                    f"{np.max(relative_difference)*100:.2f}% "
                    f"(i.e., {P[i, j]:.5e}  vs. {P[j, i]:.5e})."
                    + (" Forcing symmetry since `force_symmetry` is set to "
                       "True." if force_symmetry else "")
                )
            if not np.all(np.linalg.eigvalsh(P) >= -1e-8):
                raise ValueError(
                    f"The matrix `{name}` must be a symmetric positive "
                    f"semi-definite matrix, i.e., P >= 0, but found eigenvalue "
                    f"{np.linalg.eigvalsh(P).min():.5e} < 0."
                )

            if force_symmetry:
                return (P + P.T) / 2
            return P

        P_x = verify_symmetry_and_psd(P_x, "P_x")
        P_v = verify_symmetry_and_psd(P_v, "P_v")
        P_w = verify_symmetry_and_psd(P_w, "P_w")

        return P_x, P_v, P_w

    def disturbance_distance(
            self,
            disturbances_xvw_1: DisturbancesXVW,
            disturbances_xvw_2: DisturbancesXVW,
        ) -> float:
        """
        Compute the distance between two sets of stationary Gaussian
        disturbances.

        Args:
            disturbances_xvw_1: First `DisturbancesXVW` instance.
            disturbances_xvw_2: Second `DisturbancesXVW` instance.

        Returns:
            distance: `float` sum of the mean-vector and covariance-matrix
                      distances.
        """
        x_1, v_1, w_1 = self.check_disturbances_assumptions(disturbances_xvw_1)
        x_2, v_2, w_2 = self.check_disturbances_assumptions(disturbances_xvw_2)

        return float(np.linalg.norm(x_1.mean - x_2.mean) + \
                     np.linalg.norm(v_1.mean - v_2.mean) + \
                     np.linalg.norm(w_1.mean - w_2.mean) + \
                     np.linalg.norm(x_1.cov - x_2.cov) + \
                     np.linalg.norm(v_1.cov - v_2.cov) + \
                     np.linalg.norm(w_1.cov - w_2.cov))

    default_grid_params = {
        "N_v_loc": 5, "N_v_cov_eig": 5, "N_v_cov_theta": 5,
        "N_w_loc": 5, "N_w_cov_eig": 5, "N_w_cov_theta": 5,
    }

    def _disturbances_grid_search_components(
            self,
            grid_params: dict[str, int],
            rtol: float = 1e-4,
            atol: float = 1e-4,
        ) -> tuple[list[NDArray],
                   Callable[[NDArray], StationaryNormalDisturbancesVW | None], \
                   Callable[[StationaryNormalDisturbancesVW], bool]]:
        """
        Build the components necessary for grid search over the disturbances.

        Args:
            grid_params: `dict[str, int]` containing the grid-search parameters.

        Optional Args:
            rtol: `float` relative feasibility tolerance.
            atol: `float` absolute feasibility tolerance.

        Returns:
            points: Lists of grid points for each disturbance parameter.
            point_transform: Function mapping a grid point to process and
                             measurement distributions.
            feasible: Function checking whether transformed disturbances are
                      feasible.

        Note:
            Grid search over the initial-state distribution is not implemented,
            so `r_x_bound` must be zero.
        """
        if not self.r_x_bound == 0:
            raise NotImplementedError(
                "The grid search is not implemented to optimize over the "
                "initial state distribution. Please set `r_x_bound=0`."
            )

        # Grid parameters assertions
        keys = ["N_v_loc", "N_v_cov_eig", "N_w_loc", "N_w_cov_eig",
                "N_v_cov_theta", "N_w_cov_theta"]
        if not all(k in grid_params for k in keys):
            raise ValueError(
                "The grid parameters must contain all of the following "
                f"keys: {', '.join(keys)}."
            )
        if not all(grid_params[key] > 0 for key in keys):
            raise ValueError(
                "The grid parameters `N_v_loc`, `N_v_cov_eig`, "
                "`N_v_cov_theta`, `N_w_loc`, `N_w_cov_eig`, and "
                "`N_w_cov_theta` must be strictly positive integers (>0)."
            )
        if not all(grid_params[key]%2 == 1 for key in keys[:4]):
            raise ValueError(
                "Each number of points for `N_v_loc`, `N_v_cov_eig`, "
                "`N_w_loc`, and `N_w_cov_eig` must be odd. This is to "
                "ensure that the reference disturbances are included in "
                " the grid search."
            )

        # Parameters
        n, m, p, T = self.system.dim
        n_tril, p_tril = n*(n+1)//2, p*(p+1)//2
        n_rot,  p_rot  = n*(n-1)//2, p*(p-1)//2  # Note: n_rot = 0 if n=1
        r_v, r_w = self.r_v_bound, self.r_w_bound

        # Eigen decomposition of the reference covariance matrices
        V_ref_eig = np.linalg.eigvalsh(self.v_reference.cov) # (n,)
        W_ref_eig = np.linalg.eigvalsh(self.w_reference.cov) # (p,)

        # Centered linspace function that returns the center point if num=1
        def linspace_centered(start: float, stop: float, num: int):
            if num == 1: return np.array([(start + stop) / 2])
            return np.linspace(start, stop, num)

        # Grid parameters
        N_v_loc = grid_params["N_v_loc"]
        N_v_cov_eig = grid_params["N_v_cov_eig"]
        N_v_cov_theta = grid_params["N_v_cov_theta"]
        N_w_loc = grid_params["N_w_loc"]
        N_w_cov_eig = grid_params["N_w_cov_eig"]
        N_w_cov_theta = grid_params["N_w_cov_theta"]

        # Build lists of points
        v_loc_points = [linspace_centered(-r_v, r_v, N_v_loc)] * n
        v_cov_eig_points = [linspace_centered(1-r_v/np.sqrt(V_ref_eig.min()),
                                              1+r_v/np.sqrt(V_ref_eig.min()),
                                              N_v_cov_eig)] * n
        v_cov_theta_points = \
            [np.linspace(0, 2*np.pi, N_v_cov_theta, endpoint=False)] * n_rot

        w_loc_points = [linspace_centered(-r_w, r_w, N_w_loc)] * p
        w_cov_eig_points = [linspace_centered(1-r_w/np.sqrt(W_ref_eig.min()),
                                              1+r_w/np.sqrt(W_ref_eig.min()),
                                              N_w_cov_eig)] * p
        w_cov_theta_points = \
            [np.linspace(0, 2*np.pi, N_w_cov_theta, endpoint=False)] * p_rot

        # Concatenate all points
        points = v_loc_points + v_cov_eig_points + v_cov_theta_points + \
                 w_loc_points + w_cov_eig_points + w_cov_theta_points

        def point_transform(point: NDArray) \
            -> StationaryNormalDisturbancesVW | None:
            # Dimension check
            if not point.shape == (2*n + n_rot + 2*p + p_rot,):
                raise ValueError(
                    "The point must have shape (2*n + n_rot + 2*p + p_rot,)."
                )

            # Unpack point
            v_loc = point[:n] # (n,)
            v_cov_eig = point[n:][:n] # (n,)
            v_cov_theta = point[n + n:][:n_rot] # (n_rot,)
            w_loc = point[n + n + n_rot:][:p]
            w_cov_eig = point[n + n + n_rot + p:][:p] # (p,)
            w_cov_theta = point[n + n + n_rot + p + p:][:p_rot] # (p_rot,)

            # Early necessary Wasserstein ambiguity set constraint check
            mean_dist_v = np.sum(v_loc **2) # v_loc without added mean yet
            mean_dist_w = np.sum(w_loc **2) # w_loc without added mean yet
            lower_bound_dist_v = \
                mean_dist_v + np.sum((v_cov_eig - 1)**2) * V_ref_eig.min()
            lower_bound_dist_w = \
                mean_dist_w + np.sum((w_cov_eig - 1)**2) * W_ref_eig.min()
            if np.sqrt(lower_bound_dist_v) > (1 + rtol) * r_v + atol or \
               np.sqrt(lower_bound_dist_w) > (1 + rtol) * r_w + atol:
                return None

            def symmetric_parametrization(
                    eig: NDArray, theta: NDArray, Z_ref: NDArray
                ) -> tuple[NDArray, NDArray]:
                # Angles theta reshaping
                d = len(eig)

                # Build orthogonal matrix U
                U = np.eye(d)
                count = 0 # counter for theta angles
                for i in range(d):
                    for j in range(i+1, d):
                        R = np.eye(d)
                        c, s = np.cos(theta[count]), np.sin(theta[count])
                        R[[i, i, j, j], [i, j, i, j]] = c, -s, s, c
                        U = U @ R
                        count += 1

                # Compute symmetric transformation matrix S
                S = U @ np.diag(eig) @ U.T # (d, d)

                # Apply symmetric transformation to the reference covariance
                Z = S @ Z_ref @ S # (d, d)
                return U, Z

            # Build disturbance means
            v_loc += self.v_reference.mean # (n,)
            w_loc += self.w_reference.mean # (p,)

            # Build disturbance covariance matrices
            U_v, v_cov = symmetric_parametrization(
                v_cov_eig, v_cov_theta, self.v_reference.cov
            ) # (n, n)
            U_w, w_cov = symmetric_parametrization(
                w_cov_eig, w_cov_theta, self.w_reference.cov
            ) # (p, p)

            # Fast necessary and sufficient Wasserstein ambiguity set constraint
            UVU = U_v.T @ self.v_reference.cov @ U_v # (n, n) # (! ^T order)
            UWU = U_w.T @ self.w_reference.cov @ U_w # (p, p) # (! ^T order)
            dist_v = mean_dist_v + np.sum((v_cov_eig - 1)**2 * np.diag(UVU))
            dist_w = mean_dist_w + np.sum((w_cov_eig - 1)**2 * np.diag(UWU))

            if np.sqrt(dist_v) > (1 + rtol) * r_v + atol or \
               np.sqrt(dist_w) > (1 + rtol) * r_w + atol:
                return None

            v, w = Normal(v_loc, v_cov), Normal(w_loc, w_cov)
            return (v, w)

        def feasible(disturbances_v_w: StationaryNormalDisturbancesVW) -> bool:
            # Ensure measurement noise covariance is positive definite (>0)
            v, w = disturbances_v_w
            if np.allclose(w.cov, 0):
                return False

            # Belongs to the ambiguity set
            disturbances_xvw = StationaryNormalDisturbancesXVW(
                self.x_reference, v, w, self.T
            )
            if not DRAffineStationaryGaussianGame.in_ambiguity_set(
                    self, disturbances_xvw, rtol=rtol, atol=atol
                ):
                raise RuntimeUnreachableError()

            return True

        return points, point_transform, feasible

    @overload
    def best_disturbances_v_w_responses_to_policy_via_grid_search(
        self,
        policy: Controller,
        *,
        grid_params: Optional[dict[str, int]] = ...,
        return_grid_search_results: Literal[False] = False,
    ) -> list[StationaryNormalDisturbancesVW]: ...

    @overload
    def best_disturbances_v_w_responses_to_policy_via_grid_search(
        self,
        policy: Controller,
        *,
        grid_params: Optional[dict[str, int]] = ...,
        return_grid_search_results: Literal[True],
    ) -> tuple[StationaryNormalDisturbancesVW, float, NDArray]: ...

    def best_disturbances_v_w_responses_to_policy_via_grid_search(
            self,
            policy: Controller,
            *,
            grid_params: Optional[dict[str, int]] = None,
            return_grid_search_results: bool = False,
        ) -> list[StationaryNormalDisturbancesVW] | \
             tuple[StationaryNormalDisturbancesVW, float, NDArray]:
        """
        Solve the best-response to a given policy problem using a grid search
        over the disturbances. In other words, the method computes the worst-
        case disturbances that maximize the expected cost for the given policy.

        Args:
            policy: `Controller` for which to compute the best response.

        Optional Args:
            grid_params: `dict[str, int]` containing the grid-search parameters.
            return_grid_search_results: `bool` if True, return the grid-search
                                        details. Default is False.

        Returns:
            disturbances_v_w: Best-response process and measurement
                              distributions.
            expected_cost: `float` maximum expected cost, returned when
                           `return_grid_search_results` is True.
            cost_grid: `NDArray` cost grid, returned when
                       `return_grid_search_results` is True.

        Note:
            1. `grid_params` must define `N_v_loc`, `N_v_cov_eig`,
               `N_v_cov_theta`, `N_w_loc`, `N_w_cov_eig`, and `N_w_cov_theta`.
            2. Each value must be a strictly positive integer (>0).
            3. `N_v_loc`, `N_v_cov_eig`, `N_w_loc`, and `N_w_cov_eig` must be
               odd so that the reference disturbances are included in the grid
               search.
        """
        # Get grid search components
        if grid_params is None:
            grid_params = self.default_grid_params
        points, point_transform, feasible = \
            self._disturbances_grid_search_components(grid_params)

        # Cost associated to the fixed policy `policy_nash`
        def cost_nash(disturbances_v_w: StationaryNormalDisturbancesVW) -> float:
            if np.all(disturbances_v_w[0].loc == 0) and \
               np.all(disturbances_v_w[1].loc == 0):
                disturbances_xvw = StationaryZeroMeanNormalDisturbancesXVW(
                    x=self.x_reference,
                    v=disturbances_v_w[0],
                    w=disturbances_v_w[1],
                    T=self.T
                )
            else:
                disturbances_xvw = StationaryNormalDisturbancesXVW(
                    self.x_reference,
                    *disturbances_v_w,
                    self.T
                )

            cost = DRAffineStationaryGaussianGame.expected_cost(
                self, policy, disturbances_xvw
            )
            # Note: the use `expected_cost` of `DRAffineGaussianGame` is forced
            #       as subclasses might override it, and, e.g., they might not
            #       support non-zero mean disturbances.
            return cost

        # Run grid search again for best-response to the fixed Nash policy
        br_result = grid_search_max(
            points=points,
            point_transform=point_transform,
            feasible=feasible,
            cost=cost_nash, # cost associated to the fixed policy_nash
        )

        # Return the best-response result, or a singleton disturbance list
        v_w, _, _ = br_result
        return br_result if return_grid_search_results else [v_w]

    @overload
    def solve_max_min_via_grid_search(
        self,
        *,
        grid_params: Optional[dict[str, int]] = ...,
        return_grid_search_results: Literal[False] = False,
    ) -> StationaryNormalDisturbancesVW: ...

    @overload
    def solve_max_min_via_grid_search(
        self,
        *,
        grid_params: Optional[dict[str, int]] = ...,
        return_grid_search_results: Literal[True],
    ) -> tuple[StationaryNormalDisturbancesVW, float, NDArray]: ...

    def solve_max_min_via_grid_search(
            self,
            *,
            grid_params: Optional[dict[str, int]] = None,
            return_grid_search_results: bool = False,
        ) -> StationaryNormalDisturbancesVW | \
             tuple[StationaryNormalDisturbancesVW, float, NDArray]:
        """
        Solve the max-min problem using a grid search over the disturbances.

        Optional Args:
            grid_params: `dict[str, int]` containing the grid-search parameters.
            return_grid_search_results: `bool` indicating whether to return the
                                        maximum expected cost and cost grid.

        Returns:
            disturbances_v_w: Worst-case process and measurement distributions.
            expected_cost: `float` maximum expected cost, returned when
                           `return_grid_search_results` is True.
            cost_grid: `NDArray` cost grid, returned when
                       `return_grid_search_results` is True.

        Note:
            Grid search over the initial-state distribution is not implemented,
            so `r_x_bound` must be zero.
        """
        if not self.r_x_bound == 0:
            raise NotImplementedError(
                "The max-min problem is not implemented to optimize over the "
                "initial state distribution. Please set `r_x_bound=0`."
            )

        # Get grid search components
        if grid_params is None:
            grid_params = self.default_grid_params
        points, point_transform, feasible = \
            self._disturbances_grid_search_components(grid_params)

        def cost(disturbances_v_w: StationaryNormalDisturbancesVW) -> float:
            # Compute best-reponse LQG controller to Gaussian disturbances
            disturbances_xvw = StationaryNormalDisturbancesXVW(
                self.x_reference, *disturbances_v_w, self.T
            )
            lqg = \
               self.best_policy_responses_to_disturbances(disturbances_xvw)[0]

            # Compute expected cost
            cost = self.expected_cost(lqg, disturbances_xvw)
            return cost

        # Run grid search
        max_min_result = grid_search_max(
            points=points,
            point_transform=point_transform,
            feasible=feasible,
            cost=cost,
        )

        # Return the max-min result
        v_w, _, _ = max_min_result
        return max_min_result if return_grid_search_results else v_w

    @overload
    def analyze_max_min_via_grid_search(
        self,
        *,
        grid_params: Optional[dict[str, int]] = ...,
        visualize: bool = ...,
    ) -> tuple[tuple[StationaryNormalDisturbancesVW, float, NDArray],
               tuple[StationaryNormalDisturbancesVW, float, NDArray]]: ...

    @overload
    def analyze_max_min_via_grid_search(
        self,
        *,
        grid_params_max_min: Optional[dict[str, int]] = ...,
        grid_params_br: Optional[dict[str, int]] = ...,
        visualize: bool = ...,
    ) -> tuple[tuple[StationaryNormalDisturbancesVW, float, NDArray],
               tuple[StationaryNormalDisturbancesVW, float, NDArray]]: ...

    def analyze_max_min_via_grid_search(
            self,
            *,
            grid_params: Optional[dict[str, int]] = None,
            grid_params_max_min: Optional[dict[str, int]] = None,
            grid_params_br: Optional[dict[str, int]] = None,
            visualize: bool = False,
        ) -> tuple[tuple[StationaryNormalDisturbancesVW, float, NDArray],
                   tuple[StationaryNormalDisturbancesVW, float, NDArray]]:
        """
        Analyze the max-min problem using a grid search over the disturbances.
        More precisely, the method computes the max-min cost and the best
        response cost to the max-min policy. It then investigates whether the
        resulting policy-disturbances pair is a Nash equilibrium. Finally, for
        one-dimensional disturbances, it visualizes the grid-search results.

        Optional Args:
            grid_params: `dict[str, int]` containing grid parameters for both
                         the max-min and best-response problems.
            grid_params_max_min: `dict[str, int]` containing grid parameters
                                 for the max-min problem.
            grid_params_br: `dict[str, int]` containing grid parameters for the
                            best-response problem.
            visualize: `bool` indicating whether to visualize the grid-search
                       results.

        Returns:
            max_min_result: Tuple containing the max-min disturbances, optimal
                            cost, and cost grid.
            br_result: Tuple containing the best-response disturbances, optimal
                       cost, and cost grid.

        Note:
            1. If no grid parameters are provided, `default_grid_params` is
               used for both problems.
            2. `grid_params` cannot be combined with `grid_params_max_min` or
               `grid_params_br`.
            3. Visualization is available only for one-dimensional process and
               measurement disturbances and matching grids.
            4. Grid search over the initial-state distribution is not
               implemented, so `r_x_bound` must be zero.
        """
        if not self.r_x_bound == 0:
            raise NotImplementedError(
                "The max-min problem is not implemented to optimize over the "
                "initial state distribution. Please set `r_x_bound=0`."
            )

        # Handle default grid parameters
        if all(p is None for p in (grid_params, grid_params_br,
                                   grid_params_max_min)):
            grid_params = self.default_grid_params

        if grid_params is None and (grid_params_max_min is None or \
                                    grid_params_br is None):
            raise ValueError(
                "If `grid_params` is None, then `grid_params_max_min` and "
                "`grid_params_br` must be provided."
            )
        if grid_params is not None:
            if grid_params_max_min is not None or grid_params_br is not None:
                raise ValueError(
                    "If `grid_params` is provided, then "
                    "`grid_params_max_min` and `grid_params_br` must be None."
                )
            grid_params_max_min = grid_params
            grid_params_br = grid_params

        # Solve max-min problem via grid search
        max_min_result = self.solve_max_min_via_grid_search(
            grid_params=grid_params_max_min,
            return_grid_search_results=True,
        )
        max_min_v_w, max_min_cost, max_min_costs = max_min_result

        # Verify Nash equilibrium
        v_w_nash = max_min_v_w
        xvw_nash = StationaryNormalDisturbancesXVW(
            self.x_reference, *v_w_nash, self.T
        )
        policy_nash = self.best_policy_responses_to_disturbances(xvw_nash)[0]

        # Solve best-response to the max-min policy
        br_result = self.best_disturbances_v_w_responses_to_policy_via_grid_search(
            policy_nash,
            grid_params=grid_params_br,
            return_grid_search_results=True,
        )
        br_v_w, br_cost, br_costs = br_result

        # By construction br_cost >= max_min_cost always holds
        # If br_cost == max_min_cost, then the solution is a Nash equilibrium
        is_nash = np.isclose(br_cost, max_min_cost)
        text = f"Grid search results ({max_min_costs.size} points):\n" \
               f"   - Max-min cost: {max_min_cost:.4f}\n" \
               f"   - Best-response cost: {br_cost:.4f}\n" + \
               ("   => Nash equilibrium ✅" if is_nash else \
                "    => No Nash equilibrium ❌")
        logger.info(text)
        U_eta, q_eta = policy_nash.batch_Uq_purified_outputs(self.system)

        logger.debug(
            "Max-min disturbances (i.e., Stackelberg):\n"
            f"v: {v_w_nash[0]}\nw: {v_w_nash[1]}\n"
        )
        logger.debug(
            "Potential Nash policy:\n"
            f"U: {policy_nash.U},\nq: {policy_nash.q}\n"
            f"U_eta: {U_eta},\nq_eta: {q_eta}\n"
        )
        logger.debug(
            "Best-response disturbances to potential Nash policy:\n"
            f"v: {br_v_w[0]}\nw: {br_v_w[1]}\n"
        )

        # Visualization for 1D case
        n, m, p, T = self.system.dim
        if visualize and not (n == 1 and p == 1):
            raise NotImplementedError(
                "The visualization is only available for 1D disturbances."
            )
        if visualize and not grid_params_max_min is grid_params_br:
            raise NotImplementedError(
                "The visualization is only available for the same grid "
                "parameters for both max-min and best-response problems."
            )
        if visualize and n == 1 and p == 1:
            points, point_transform, feasible = \
                self._disturbances_grid_search_components(
                    cast(dict[str, int], grid_params_max_min)
                )

            logger.debug("Visualizing 1D grid search results...")
            self._visualize_1d_max_min_grid_search_analysis(
                points, point_transform,
                max_min_result, br_result
            )

        return max_min_result, br_result

    def _visualize_1d_max_min_grid_search_analysis(
            self,
            points, point_transform,
            max_min_result, br_result
        ) -> None:
        """
        Visualizes one-dimensional max-min and best-response grid searches.

        Args:
            points: Grid points for the disturbance parameters.
            point_transform: Function mapping a point to process and
                             measurement distributions.
            max_min_result: Tuple containing the max-min disturbances, cost,
                            and cost grid.
            br_result: Tuple containing the best-response disturbances, cost,
                       and cost grid.

        Note:
            This helper assumes one-dimensional process and measurement
            disturbances and therefore four grid axes.
        """
        # Unpack results
        (_, _, max_min_costs), (_, _, br_costs) = max_min_result, br_result
        max_min_costs: np.ma.MaskedArray
        br_costs: np.ma.MaskedArray
        assert max_min_costs.ndim == br_costs.ndim == len(points) == 4

        # Find argmax indices
        def max_indices(x: np.ma.MaskedArray) -> np.ndarray:
            return np.array(np.unravel_index(np.ma.argmax(x), x.shape))
        max_min_ind, br_ind = max_indices(max_min_costs), max_indices(br_costs)

        # Costs range for consistent colorbar
        costs_range = (min(max_min_costs.min(), br_costs.min()), \
                       max(max_min_costs.max(), br_costs.max()))

        # Labels
        labels = [r"$\bar{v}$ mean", r"$\sigma_v$ std",
                  r"$\bar{w}$ mean", r"$\sigma_w$ std"]
        short_labels = [r"\bar{v}", r"\sigma_v",
                        r"\bar{w}", r"\sigma_w"]
        label_star = r"$(\bar{v}^\ast, \bar{w}^\ast, V^\ast, W^\ast)$"

        assert all(i%2 == 1 for i in max_min_costs.shape)
        ref_indices = ((np.array(max_min_costs.shape)-0.5)/2).astype(int)
        ref_point = np.array([points[k][ref_indices[k]] for k in range(4)])

        # Visualization parameters
        plt.ioff()
        DPI = 400
        DURATION = 5

        # Ticks
        def ticks_to_str(ticks: list[float]) -> list[str]:
                ticks_str = [f"{t:.1f}" for t in ticks]
                mid = len(ticks)//2
                ticks_str[mid] = r"$\mathbf{" + ticks_str[mid] + r"}$"
                return ticks_str
        ticks = []
        for i in range(4):
            ticks.append([])
            for p in points[i]:
               point = ref_point.copy()
               point[i] = p
               v, w = point_transform(point)
               point = [v.mean.item(), v.std, w.mean.item(), w.std]
               ticks[i].append(point[i])
        tick_labels = [ticks_to_str(t) for t in ticks]
        tick_indices = [np.arange(len(t)) for t in ticks]

        def plot_3d(
                v_loc: str | int | None = None,
                v_std: str | int | None = None,
                w_loc: str | int | None = None,
                w_std: str | int | None = None,
                values: str = "max_min",
                savefig: Optional[str | Path] = None,
            ):
            # Select values
            assert values in ("max_min", "br")
            costs = max_min_costs if values == "max_min" else br_costs
            argmax_ind = max_min_ind if values == "max_min" else br_ind
            title = "Max-min" if values == "max_min" else "Best-response"

            # Handle arguments
            args = [v_loc, v_std, w_loc, w_std]
            x = [arg == "x" for arg in args].index(True)
            y = [arg == "y" for arg in args].index(True)
            z = [arg == "z" for arg in args].index(True)
            h = [i in (x, y, z) for i in range(4)].index(False)
            h_index = argmax_ind[h] if args[h] is None else args[h]

            # Reshape costs
            costs_reshaped = costs.transpose(x, y, z, h)[..., h_index]

            # Meshgrid
            xx, yy, zz = np.meshgrid(
                tick_indices[x], tick_indices[y], tick_indices[z], indexing='ij'
            )

            # 3D plot
            fig = plt.figure(figsize=(10, 6))
            ax = fig.add_subplot(111, projection='3d')
            sc = ax.scatter(
                x=xx.flatten(), y=yy.flatten(), z=zz.flatten(),
                c=costs_reshaped.flatten(), cmap='RdYlGn_r', s=80,
                norm=colors.Normalize(*costs_range),
            )

            # Colorbar
            fig.colorbar(sc, label='Expected cost', pad=0.2)

            # Axis labels
            ax.set_xlabel(labels[x])
            ax.set_ylabel(labels[y])
            ax.set_zlabel(labels[z]) # type: ignore[call-arg]

            # Axis ticks
            ax.set_xticks(tick_indices[x])
            ax.set_yticks(tick_indices[y])
            ax.set_zticks(tick_indices[z]) # type: ignore[call-arg]
            ax.set_xlim(0, len(tick_labels[x])-1)
            ax.set_ylim(0, len(tick_labels[y])-1)
            ax.set_zlim(0, len(tick_labels[z])-1) # type: ignore[call-arg]
            ax.set_xticklabels(tick_labels[x])
            ax.set_yticklabels(tick_labels[y])
            ax.set_zticklabels(tick_labels[z]) # type: ignore[call-arg]

            # Title
            ax.set_title(
                title + " expected cost\n" +
                f"(for ${short_labels[h]} = {ticks[h][h_index]:.1f}$)"
            )

            # Adjust layout
            fig.subplots_adjust(bottom=0.2)

            # Mark the optimizer
            if h_index == argmax_ind[h]:
                ax.scatter(
                    *argmax_ind[[x, y, z]], color="white", edgecolors="red",
                    marker="*", s=200, linewidth=2, label=label_star,
                )
                ax.legend(loc='lower left')

            # Show or save figure
            if not savefig:
                plt.show()
            else:
                plt.savefig(savefig, bbox_inches='tight', dpi=DPI,
                            pad_inches=0.5)
                plt.close(fig)

        def plot_2d(
                v_loc: str | int | None = None,
                v_std: str | int | None = None,
                w_loc: str | int | None = None,
                w_std: str | int | None = None,
                values: str = "max_min",
                savefig: Optional[str | Path] = None,
            ):
            # Select values
            assert values in ("max_min", "br")
            costs = max_min_costs if values == "max_min" else br_costs
            argmax_ind = max_min_ind if values == "max_min" else br_ind
            title = "Max-min" if values == "max_min" else "Best-response"

            # Handle arguments
            args = [v_loc, v_std, w_loc, w_std]
            x = [arg == "x" for arg in args].index(True)
            y = [arg == "y" for arg in args].index(True)
            h_1 = [i in (x, y) for i in range(4)].index(False)
            h_2 = [i in (x, y, h_1) for i in range(4)].index(False)
            h_1_index = argmax_ind[h_1] if args[h_1] is None else args[h_1]
            h_2_index = argmax_ind[h_2] if args[h_2] is None else args[h_2]

            # Reshape costs
            costs_reshaped = \
                costs.transpose(x, y, h_1, h_2)[..., h_1_index, h_2_index]

            # Max-min 2D heatmap plot
            fig, ax = plt.subplots(constrained_layout=True)
            im = ax.imshow(
                costs_reshaped.T, interpolation='nearest', cmap='RdYlGn_r',
                origin='lower', vmin=costs_range[0], vmax=costs_range[1]
            )

            # Axis labels
            ax.set_xlabel(labels[x])
            ax.set_ylabel(labels[y])

            # Axis ticks
            ax.set_xticks(tick_indices[x])
            ax.set_yticks(tick_indices[y])
            ax.set_xticklabels(tick_labels[x])
            ax.set_yticklabels(tick_labels[y])

            # Title
            ax.set_title(
                title + " expected cost\n" +
                f"(for ${short_labels[h_1]} = {ticks[h_1][h_1_index]:.1f}$," +
                f" ${short_labels[h_2]} = {ticks[h_2][h_2_index]:.1f}$)"
            )

            # Colorbar
            fig.colorbar(im, label='Expected cost', pad=0.2)

            # Mark the optimizer
            if h_1_index == argmax_ind[h_1] and h_2_index == argmax_ind[h_2]:
                plt.scatter(
                    *argmax_ind[[x,y]], color="white", edgecolors="red",
                    marker="*", s=200, linewidth=2, label=label_star,
                )
                plt.legend(loc="lower left")

            # Show or save figure
            if not savefig:
                plt.show()
            else:
                plt.savefig(savefig, bbox_inches='tight', dpi=DPI,
                            pad_inches=0.5)
                plt.close(fig)

        V_LOC, V_STD, W_LOC, W_STD = 0, 1, 2, 3
        # Temporary folder for video generation
        temp_folder = OUT_FOLDER / "temp"
        temp_folder.mkdir(exist_ok=True)
        output_video_prefix = OUT_FOLDER / "grid_search_"

        # Max-min plots and videos

        # 3D plot for (v_loc, v_std, w_std) with optimal w_loc
        plot_3d(
            v_loc="x", v_std="y", w_std="z", w_loc=None,
            savefig=f"{output_video_prefix}max_min_3d_v_loc_v_std.png"
        )

        # Generate video for (v_loc, v_std, w_std) looping over w_loc
        digits = len(str(len(points[W_LOC])))
        paths = []
        for i in range(len(points[W_LOC])):
            path = temp_folder / f"temp{i:0{digits}d}.png"
            plot_3d(v_loc="x", v_std="y", w_std="z", w_loc=i, savefig=path)
            paths.append(path)
        video.generate_video(
            paths, f"{output_video_prefix}max_min_3d.mp4",
            duration=DURATION
        )

        # Generate video for (v_loc, w_loc) looping over v_std
        digits = len(str(len(points[V_STD])))
        paths = []
        for i in range(len(points[V_STD])):
            path = temp_folder / f"temp{i:0{digits}d}.png"
            plot_2d(v_loc="x", w_loc="y", v_std=i, w_std=None, savefig=path)
            paths.append(path)
        video.generate_video(
            paths, f"{output_video_prefix}max_min_2d_0.mp4",
            duration=DURATION
        )

        # Generate video for (v_loc, v_std) looping over w_std
        digits = len(str(len(points[W_STD])))
        paths = []
        for i in range(len(points[W_STD])):
            path = temp_folder / f"temp{i:0{digits}d}.png"
            plot_2d(v_loc="x", v_std="y", w_std=i, w_loc=None, savefig=path)
            paths.append(path)
        video.generate_video(
            paths, f"{output_video_prefix}max_min_2d_1.mp4",
            duration=DURATION
        )

        # Best-reponse plots and videos

        # 3D plot for (v_loc, v_std, w_std) with optimal w_loc
        plot_3d(
            v_loc="x", v_std="y", w_std="z", w_loc=None, values="br",
            savefig=f"{output_video_prefix}br_3d_v_loc_v_std.png"
        )

        # Generate video for (v_loc, v_std, w_std) looping over w_loc
        digits = len(str(len(points[W_LOC])))
        paths = []
        for i in range(len(points[W_LOC])):
            path = temp_folder / f"temp{i:0{digits}d}.png"
            plot_3d(v_loc="x", v_std="y", w_std="z", w_loc=i, values="br",
                    savefig=path)
            paths.append(path)
        video.generate_video(
            paths, f"{output_video_prefix}br_3d.mp4",
            duration=DURATION
        )

        # Generate video for (v_loc, w_loc) looping over v_std
        digits = len(str(len(points[V_STD])))
        paths = []
        for i in range(len(points[V_STD])):
            path = temp_folder / f"temp{i:0{digits}d}.png"
            plot_2d(v_loc="x", w_loc="y", v_std=i, w_std=None, values="br",
                    savefig=path)
            paths.append(path)
        video.generate_video(
            paths, f"{output_video_prefix}br_2d_0.mp4",
            duration=DURATION
        )

        # Generate video for (v_loc, v_std) looping over w_std
        digits = len(str(len(points[W_STD])))
        paths = []
        for i in range(len(points[W_STD])):
            path = temp_folder / f"temp{i:0{digits}d}.png"
            plot_2d(v_loc="x", v_std="y", w_std=i, w_loc=None, values="br",
                    savefig=path)
            paths.append(path)
        video.generate_video(
            paths, f"{output_video_prefix}br_2d_1.mp4",
            duration=DURATION
        )

    def _visualize_iterated_best_response(
            self,
            details: BestResponseIterations[Controller, DisturbancesXVW],
            title: str,
            output_html: Path | str
        ) -> None:
        """
        Visualize the iterated best response iterations.

        Args:
            details: `BestResponseIterations` to visualize.
            title: `str` plot title.
            output_html: `Path` or `str` output path for the HTML plot.

        Note:
            Visualization is implemented only for affine controllers and
            stationary Gaussian disturbances.
        """
        if not issubclass(details.x_type, HistoryAffineController) or \
           not issubclass(details.y_type, StationaryNormalDisturbancesXVW):
            raise NotImplementedError(
                "Visualization is only implemented for "
                "`HistoryAffineController` and "
                "`StationaryNormalDisturbancesXVW`."
            )
        details_cast = cast(
            BestResponseIterations[HistoryAffineController,
                                   StationaryNormalDisturbancesXVW], details)

        nature_starting = details_cast.order == "yx"
        index_offset = 0 if nature_starting else 0.5

        # Unpack details
        disturbances = details_cast.ys
        xs, vs, ws = map(list, zip(*disturbances))

        # Initial state x
        subplot_graph_x, subplot_evolution_x = \
            vis.disturbance_evolution_plotly_plots(
                xs, self.x_reference, self.r_x_bound, "x", r"\mathrm{x}",
                r"$\text{Initial state disturbance } \mathrm{x}$",
                vis.COLOR_INITIAL_STATE,
                offset=index_offset
            )

        # Process disturbance v
        subplot_graph_v, subplot_evolution_v = \
            vis.disturbance_evolution_plotly_plots(
                vs, self.v_reference, self.r_v_bound, "v", "v",
                r"$\text{Process disturbance } v$",
                vis.COLOR_PROCESS,
                offset=index_offset
            )

        # Measurement disturbance w
        subplot_graph_w, subplot_evolution_w = \
            vis.disturbance_evolution_plotly_plots(
                ws, self.w_reference, self.r_w_bound, "w", "w",
                r"$\text{Measurement disturbance } w$",
                vis.COLOR_MEASUREMENT,
                offset=index_offset
            )

        # Expected cost
        subplot_cost = vis.cost_evolution_plotly_plot(
            details_cast.payoffs,
            iteration_scaling_factor=0.5,
            offset=0.5,
        )

        # Game description table
        N_dim = 3
        additional_mid_variables = [
             r"$\text{Starting player }$",
        ] + ([
            r"$\text{Initial initial state disturbance } x^0$",
            r"$\text{Initial process disturbance } v^0$",
            r"$\text{Initial measurement disturbance } w^0$",
        ] if nature_starting else [
            r"$\text{Initial policy } \pi^0$",
        ])

        additional_mid_values = [
            r"$\text{Nature}$",
            details_cast.ys[0].x.latex(decimals=1, max_dim=N_dim),
            details_cast.ys[0].v.latex(decimals=1, max_dim=N_dim),
            details_cast.ys[0].w.latex(decimals=1, max_dim=N_dim),
        ] if nature_starting else [
            r"$\text{Control engineer}$",
            details_cast.xs[0].latex(decimals=1, max_dim=N_dim),
        ]

        system_description = vis.game_description_plotly_table(
            self,
            additional_mid_variables=additional_mid_variables,
            additional_mid_values=additional_mid_values,
        )

        # Description
        text_nature_starting = [
            (
                r"$\text{Starting player is Nature with initial disturbances } "
                r"\mathbb P^0 = (v^0, w^0) \text{ with } v^0 \sim"
                + details_cast.ys[0].v.latex(
                    decimals=1, max_dim=N_dim
                )[1:-1]
                + r", \text{ and } w^0 \sim"
                + details_cast.ys[0].w.latex(
                    decimals=1, max_dim=N_dim
                )[1:-1]
                + ".$"
            ),
            (
                r"$\text{Then, in turns, for } k=0, 1, \dots \text{, the "
                r"control engineer picks a policy } \pi^{k+\frac{1}{2}}"
                r"\text{, followed by Nature picking disturbances } "
                r"\mathbb P^{k+1} = (v^{k+1}, w^{k+1}).$"
            ),
            (
                r"$\text{Any cost of the form } J^{k+\frac{1}{2}} \text{ is "
                r"the expected cost right after the controller engineer has "
                r"picked a policy } \pi^{k+\frac{1}{2}}.$"
            ),
            (
                r"$\text{Any cost of the form } J^{k+1} \text{ is the "
                r"expected cost right after Nature has picked disturbances } "
                r"\mathbb P^{k+1} = (v^{k+1}, w^{k+1}).$"
            ),
        ]
        text_controller_starting = [
            (
                r"$\text{Starting player is the control engineer with initial "
                r"policy } \pi^0="
                + details_cast.xs[0].latex(
                    decimals=1, max_dim=N_dim
                )[1:-1]
                + ".$"
            ),
            (
                r"$\text{Then, in turns, for } k=0, 1, \dots \text{, Nature "
                r"picks disturbances } \mathbb P^{k+\frac{1}{2}} \text{, "
                r"followed by the controller engineer picking a policy } "
                r"\pi^{k+1}.$"
            ),
            (
                r"$\text{Any cost of the form } J^{k+\frac{1}{2}} \text{ is "
                r"the expected cost right after Nature has picked "
                r"disturbances } \mathbb P^{k+\frac{1}{2}} = "
                r"(v^{k+\frac{1}{2}}, w^{k+\frac{1}{2}}).$"
            ),
            (
                r"$\text{Any cost of the form } J^{k+1} \text{ is the "
                r"expected cost right after the control engineer has picked a "
                r"policy } \pi^{k+1}.$"
            ),
        ]

        description = go.Table(
            header=dict(values=[""], fill_color="white", line_color="white"),
            cells=dict(
                values=[
                    text_nature_starting if nature_starting else
                    text_controller_starting
                    ],
                align="left",
                font=dict(size=16),
                fill_color="white",
                line_color="white"
            )
        )

        # Wasserstein ambiguity set
        # Plot layout
        plot = [
            [
                subplot_graph_x, subplot_evolution_x
            ],
            [
                subplot_graph_v, subplot_evolution_v
            ],
            [
                subplot_graph_w, subplot_evolution_w
            ],
            [
                subplot_cost,
                {
                    "title": r"$\text{System and parameters}$",
                    "traces": system_description,
                }
            ],
            [
                {
                    "title": r"$\text{Iterated best response algorithm}$",
                    "traces": description,
                    "colspan": 2,
                }
            ],
        ]

        # Build plot
        build_plotly_plot(
            plot=plot,
            title=title,
            output_html=output_html,
            open_browser=False,
            hover_mode="closest",
        )

        logger.info(
            f"Successfully saved the iterated best response plot `{title}` "
            f"to `{output_html}`."
        )
