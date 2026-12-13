# Typing
from typing import Literal, Optional, overload, cast, Sequence

# NumPy
import numpy as np
from numpy.typing import NDArray

# Python
from pathlib import Path
from tqdm import tqdm

# SciPy
from scipy.optimize import minimize
from scipy.linalg import sqrtm

# CVXPY
import cvxpy as cp

# Plotly
import plotly.graph_objects as go

# DR-LQG
from drlqg.systems import LinearZeroMeanGaussianSystem
from drlqg.controllers import Controller, LQGZeroMeanController, \
    HistoryAffineController
from drlqg.distributions import Normal
from drlqg.disturbances import DisturbancesXVW, ZeroMeanNormalDisturbancesXVW, \
    StationaryZeroMeanNormalDisturbancesXVW
from drlqg.minmax import BestResponseIterations
from drlqg.game.affine_stationary_gaussian import DRAffineStationaryGaussianGame
from drlqg.game.linear_zero_mean_gaussian import DRLinearZeroMeanGaussianGame
from drlqg.game.gelbrich_sdp import solve_sdp_optimization_gelbrich_general
from drlqg.game.utils import get_step_size_function, STEP_SIZES
from drlqg.utils import OUT_FOLDER
from drlqg import visualization as vis

# Utils
from alutils import get_logger
from alutils.plotly import build_plotly_plot
logger = get_logger(__name__)


class DRLinearStationaryZeroMeanGaussianGame(
        DRLinearZeroMeanGaussianGame, DRAffineStationaryGaussianGame
    ):
    """
    Special case of `DRAffineGaussianGame` where the policies are restricted to
    linear policies (without affine terms, i.e., `q=0`), and the disturbances
    are restricted to zero-mean Gaussian distributions.

    Assumptions:
        1. The initial state distribution `x_0` is zero-mean with zero
           covariance, i.e., `Dirac(0)` or `Normal(0, 0)`.
        2. The reference distributions are assumed to be zero-mean Gaussian
           distributions with positive definite covariance matrices, i.e.,
           `v_reference.mean = 0` and `v_reference.cov > 0`, and
           `w_reference.mean = 0` and `w_reference.cov > 0`.
        3. The Wasserstein radii are assumed to be positive scalars, i.e.,
           `r_v_bound > 0` and `r_w_bound > 0`.
    """

    def __init__(
            self,
            system: LinearZeroMeanGaussianSystem,
            *,
            x_reference: Optional[Normal] = None,
            v_reference: Optional[Normal] = None,
            w_reference: Optional[Normal] = None,
            xvw_reference: Optional[StationaryZeroMeanNormalDisturbancesXVW] \
                = None,
            r_x_bound: float,
            r_v_bound: float,
            r_w_bound: float,
        ):
        """
        Initializes the stationary zero-mean Gaussian game.

        Args:
            system: `LinearZeroMeanGaussianSystem` to control.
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
            xvw_reference: `StationaryZeroMeanNormalDisturbancesXVW` containing
                           the three reference distributions.

        Note:
            1. The distributions of the `system` are irrelevant.
            2. The current and initial states of the `system` are irrelevant.
        """
        if xvw_reference is None:
            if x_reference is None or v_reference is None or \
               w_reference is None:
                raise ValueError(
                    "If `xvw_reference` is not provided, then "
                    "`x_reference`, `v_reference`, and `w_reference` "
                    "must be provided."
                )
            xvw_reference = StationaryZeroMeanNormalDisturbancesXVW(
                x=x_reference,
                v=v_reference,
                w=w_reference,
                T=system.T
            )

        if not isinstance(xvw_reference,
                          StationaryZeroMeanNormalDisturbancesXVW):
            raise TypeError(
                "The reference disturbances must be a "
                "`StationaryZeroMeanNormalDisturbancesXVW` instance."
            )

        # System type check
        if not isinstance(system, LinearZeroMeanGaussianSystem):
            raise ValueError(
                "The system must be a `LinearZeroMeanGaussianSystem`."
            )

        DRAffineStationaryGaussianGame.__init__(
            self,
            system=system,
            xvw_reference=xvw_reference,
            r_x_bound=r_x_bound,
            r_v_bound=r_v_bound,
            r_w_bound=r_w_bound,
        )

    @property
    def xvw_reference(self) -> StationaryZeroMeanNormalDisturbancesXVW:
        """
        `StationaryZeroMeanNormalDisturbancesXVW`: the stationary zero-mean
        Gaussian reference disturbances of the game.
        """
        return cast(StationaryZeroMeanNormalDisturbancesXVW,
                    super().xvw_reference)

    def check_disturbances_assumptions(
            self,
            disturbances_xvw: DisturbancesXVW,
        ) -> StationaryZeroMeanNormalDisturbancesXVW:
        """
        Verify that the disturbances are stationary zero-mean `Normal`
        distributions.

        Args:
            disturbances_xvw: `DisturbancesXVW` to verify.

        Returns:
            disturbances_xvw: The verified
                              `StationaryZeroMeanNormalDisturbancesXVW`
                              instance.
        """
        super().check_disturbances_assumptions(disturbances_xvw)

        if not isinstance(disturbances_xvw,
                          StationaryZeroMeanNormalDisturbancesXVW):
            raise ValueError(
                "The disturbances are assumed to be stationary zero-mean "
                "`Normal` distributions."
            )
        return disturbances_xvw

    def best_policy_responses_to_disturbances(
            self, disturbances_xvw: DisturbancesXVW
        ) -> Sequence[LQGZeroMeanController]:
        """
        Computes the best linear policy (without affine terms) response to
        zero-mean Gaussian disturbances.

        Args:
            disturbances_xvw: `DisturbancesXVW` for which to compute a best
                              policy response.

        Returns:
            policies: `Sequence[LQGZeroMeanController]` containing the best
                      policy response.

        Note:
            The returned sequence contains a single policy.
        """

        # Verify assumptions: zero-mean Gaussian disturbances
        disturbances_xvw = self.check_disturbances_assumptions(disturbances_xvw)

        # Unpack disturbances
        xvw = disturbances_xvw

        # Build Linear Gaussian System
        system = LinearZeroMeanGaussianSystem.copy_with_disturbances(
            self.system, v_t=xvw.v_t, w_t=xvw.w_t,
        )

        # Build LQG controller
        # Avoid to recompute the matrix K in the LQG controller since the LQR
        # part is fixed. Only the Kalman filter needs to be recomputed (TODO).
        lqg = LQGZeroMeanController(system, xvw.x)

        # Singleton list
        return [lqg]

    def best_disturbances_responses_to_policy(
            self,
            policy: Controller,
            *,
            optimal_substitute_xvw: \
                Optional[ZeroMeanNormalDisturbancesXVW] = None,
            mode: Literal["non_linear_equations", "sdp", "sdp_dual_tests"] = \
                  "non_linear_equations"
        ) -> Sequence[StationaryZeroMeanNormalDisturbancesXVW]:
        """
        Computes the best zero-mean Gaussian disturbances response to a linear
        policy (i.e., without any affine terms).

        Args:
            policy: `HistoryAffineController` linear policy with `q=0`.

        Optional Args:
            optimal_substitute_xvw:
                `StationaryZeroMeanNormalDisturbancesXVW` used when the best
                response is not unique.
            mode: `str` that specifies the method to compute the best response
                  disturbances. The options are:
                  - `non_linear_equations`: solve the non-linear equations as
                    described in Nicolas' paper.
                  - `sdp`: solve a semidefinite program (SDP) reformulation using
                    CVXPY.
                  - `sdp_dual_tests`: solve the SDP and perform duality tests.

        Returns:
            disturbances_xvw: `Sequence` containing the best-response
                              `StationaryZeroMeanNormalDisturbancesXVW`
                              instances.

        Note:
            `optimal_substitute_xvw` is supported only in `non_linear_equations`
            mode.
        """

        # Optimal substitute support
        opt_sub = optimal_substitute_xvw
        if opt_sub is not None and \
           not isinstance(opt_sub, StationaryZeroMeanNormalDisturbancesXVW):
            raise TypeError(
                "If provided, the `optimal_substitute_xvw` must be a "
                "`StationaryZeroMeanNormalDisturbancesXVW` instance."
            )

        if opt_sub is not None and not mode == "non_linear_equations":
            raise NotImplementedError(
                "The `optimal_substitute_xvw` can only be used in the "
                "`non_linear_equations` mode. For the other modes, the "
                "`optimal_substitute_xvw` is not supported."
            )

        if mode == "non_linear_equations":
            return self \
                ._best_disturbances_responses_to_policy_non_linear_equations(
                    policy, optimal_substitute_xvw=opt_sub
                )
        elif mode == "sdp":
            return self._best_disturbances_responses_to_policy_sdp(policy)
        elif mode == "sdp_dual_tests":
            return self._best_disturbances_responses_to_policy_sdp(
                policy, sdp_dual_test=True
            )
        else:
            raise ValueError(
                "The mode must be either `non_linear_equations`, `sdp`, "
                "or `sdp_dual_tests`."
            )

    def _best_disturbances_responses_to_policy_sdp(
            self,
            policy: Controller,
            *,
            sdp_dual_test: bool = False
        ) -> list[StationaryZeroMeanNormalDisturbancesXVW]:
        """
        Computes the best disturbances response using a semidefinite program.

        Args:
            policy: `Controller` for which to compute the best response.

        Optional Args:
            sdp_dual_test: `bool` indicating whether to run duality checks.

        Returns:
            disturbances_xvw: List containing the best stationary zero-mean
                              Gaussian disturbances response.

        Note:
            The returned list contains a single response.
        """

        # Policy assumptions: linear controller without affine terms
        policy = self.check_policy_assumptions(policy)

        # Compute matrices P_v, P_w
        P_x, P_v, P_w = self.compute_policy_P_stationary_matrices(policy)

        def solve_sdp(G: NDArray, Z_ref: NDArray, r_z: float) -> NDArray:
            """
            Solve the following SDP problem:

            max    trace(G @ Z)
            s.t.   W(Z, Z_ref) <= r_z
                   Z >> 0

                   where W(Z, Z_ref) is the Wasserstein distance between the two
                   zero-mean Gaussian distributions with covariance matrices Z
                   and Z_ref, respectively.

            Assumptions:
                1. `Z_ref` is a symmetric positive definite matrix, i.e.,
                   `Z_ref > 0`.
                2. `G` is a symmetric positive semi-definite matrix, i.e.,
                   `G >= 0`. It may be the zero matrix.

            Args:
                G: `NDArray` symmetric positive semi-definite cost matrix.
                Z_ref: `NDArray` symmetric positive definite reference
                       covariance matrix.
                r_z: `float` Wasserstein radius.

            Returns:
                Z: `NDArray` optimal covariance matrix.
            """
            # Dimensions
            d = Z_ref.shape[0]

            # Compute (Z_ref)^{-1}, (Z_ref)^{1/2} and (Z_ref)^{-1/2}
            Z_ref_inv = np.linalg.inv(Z_ref)
            Z_ref_half = sqrtm(Z_ref)
            Z_ref_half_inv = np.linalg.inv(Z_ref_half)
            I = np.eye(d)

            # Optimization variable
            X = cp.Variable((2*d, 2*d), symmetric=True)

            # Cost matrix
            C = np.zeros((2*d ,2*d))  # (2n, 2n) symmetric
            C[:d, :d] = - Z_ref_half_inv @ G @ Z_ref_half_inv

            # Inequality constraint components
            A = np.block([
                [Z_ref_inv,    -I],
                [       -I, Z_ref]
            ]) # (2n, 2n) symmetric
            b = r_z**2

            # Define problem
            objective = cp.Minimize(cp.trace(C @ X))
            constraints = [
                cp.trace(A @ X) <= b,
                X[d:, d:] == I,
                X >> 0,
            ]
            problem = cp.Problem(objective, constraints)

            # Solve
            problem.solve()

            # Verify problem status
            if not problem.status == cp.OPTIMAL:
                raise ValueError(
                    "Solving the SDP did not yield an optimal solution. "
                    "Problem status: " + problem.status + "."
                )

            # Transform solution (X -> Z_tilde -> Z)
            Z_tilde = X.value[:d, :d] # (d, d)
            Z = Z_ref_half_inv @ Z_tilde @ Z_ref_half_inv # (d, d)

            # SDP duality tests if `sdp_dual_test` is True
            if sdp_dual_test:

                if np.all(G == 0):
                    raise NotImplementedError(
                        "The matrix G must not be a zero matrix for the SDP "
                        "dual tests."
                    )

                # 1) Dual problem with dual variables Y and z
                Y = cp.Variable((d, d), symmetric=True)
                z = cp.Variable()
                II = np.r_[np.zeros((d, d)), np.eye(d)]
                objective = cp.Maximize(-cp.trace(Y) - r_z**2 * z)
                constraints = [
                    z >= 0,
                    C + II @ Y @ II.T + z * A >> 0,
                ]
                problem_dual = cp.Problem(objective, constraints)
                problem_dual.solve()

                # 2) Dual problem with dual variable z
                d_G, U_G = np.linalg.eigh(G)
                UZU = U_G.T @ Z_ref @ U_G
                def objective(z: float) -> float:
                    zI_D_inv = np.diag(1/(z - d_G))
                    J = z * (np.trace(Z_ref) - r_z**2) + \
                        -z**2 * np.trace(zI_D_inv @ UZU)
                    return -J
                problem_dual_2 = minimize(
                    objective, d_G.max() + 1e-6, method='L-BFGS-B',
                    bounds=[(d_G.max() + 1e-14, None)]
                )

                J_1 = cast(float, problem.value)
                J_2 = cast(float, problem_dual.value)
                J_3 = cast(float, -problem_dual_2.fun)

                # Assert that strong duality holds and that the costs are equal
                assert np.isclose(J_1, J_2, rtol=1e-2, atol=1e-3) and \
                       np.isclose(J_1, J_3, rtol=1e-4, atol=1e-4)

                # Compute the derivative of the dual problem 2)
                def derivative_1(z: float) -> float:
                    zI_D_inv = np.diag(1/(z - d_G))
                    return -r_z**2 + np.trace(Z_ref) + \
                           -2 * z * np.trace(zI_D_inv @ UZU) + \
                           z**2 * np.trace(UZU @ zI_D_inv @ zI_D_inv)

                def derivative_2(z: float) -> float:
                    return np.trace(np.diag(d_G**2/(z-d_G)**2) @ UZU) - r_z**2

                # Assert that the derivatives are close to zero at the optimal z
                z_opt = problem_dual_2.x.item()
                assert np.isclose(derivative_1(z_opt)/J_1, 0,
                                  rtol=1e-4, atol=1e-4) or \
                       derivative_1(z_opt) < 0
                assert np.isclose(derivative_2(z_opt)/J_1, 0,
                                  rtol=1e-4, atol=1e-4) or \
                       derivative_2(z_opt) < 0

            return Z

        # Solve problem for the initial state, i.e., determine X
        X = self.x_reference.cov
        if not np.all(np.abs(P_x) < 1e-8) and not self.r_x_bound == 0:
            X = solve_sdp(P_x, self.x_reference.cov, self.r_x_bound)

        # Solve problem for the process noise, i.e., determine V
        V = self.v_reference.cov
        if not np.all(np.abs(P_v) < 1e-8) and not self.r_v_bound == 0:
            V = solve_sdp(P_v, self.v_reference.cov, self.r_v_bound)

        # Solve problem for the measurement noise, i.e., determine W
        W = self.w_reference.cov
        if not np.all(np.abs(P_w) < 1e-8) and not self.r_w_bound == 0:
            W = solve_sdp(P_w, self.w_reference.cov, self.r_w_bound)

        # Build the best-response disturbances
        disturbances_xvw = StationaryZeroMeanNormalDisturbancesXVW(
            x_cov=X, v_cov=V, w_cov=W, T=self.T
        )

        # Singleton list
        # Note: there might be other optimal ones when any of the matrices P_x,
        #       P_v, P_w are zero matrices.
        return [disturbances_xvw]

    def _best_disturbances_responses_to_policy_non_linear_equations(
            self, policy: Controller,
            *,
            optimal_substitute_xvw: \
                Optional[StationaryZeroMeanNormalDisturbancesXVW] = None
        ) -> list[StationaryZeroMeanNormalDisturbancesXVW]:
        """
        Computes the best response by solving the nonlinear optimality
        equations.

        Args:
            policy: `Controller` for which to compute the best response.

        Optional Args:
            optimal_substitute_xvw: Stationary zero-mean Gaussian disturbances
                                    used when a best response is not unique.

        Returns:
            disturbances_xvw: List containing the best stationary zero-mean
                              Gaussian disturbances response.

        Note:
            The returned list contains a single response.
        """

        # Policy assumptions: linear controller without affine terms
        policy = self.check_policy_assumptions(policy)

        # Compute matrices P_x, P_v, P_w
        P_x, P_v, P_w = self.compute_policy_P_stationary_matrices(policy)

        # Optimal substitute check
        opt_sub = optimal_substitute_xvw
        if opt_sub is not None and \
           not isinstance(opt_sub, StationaryZeroMeanNormalDisturbancesXVW):
            raise TypeError(
                "If provided, the `optimal_substitute_xvw` must be a "
                "`StationaryZeroMeanNormalDisturbancesXVW` instance."
            )

        X = solve_sdp_optimization_gelbrich_general(
            P_x, self.x_reference.cov, self.r_x_bound,
            cov_optimal_substitute=opt_sub.x.cov if opt_sub else None
        )

        V = solve_sdp_optimization_gelbrich_general(
            P_v, self.v_reference.cov, self.r_v_bound,
            cov_optimal_substitute=opt_sub.v.cov if opt_sub else None
        )

        W = solve_sdp_optimization_gelbrich_general(
            P_w, self.w_reference.cov, self.r_w_bound,
            cov_optimal_substitute=opt_sub.w.cov if opt_sub else None
        )

        # Build the best-response disturbances
        disturbances_xvw = StationaryZeroMeanNormalDisturbancesXVW(
            x_cov=X, v_cov=V, w_cov=W, T=self.T
        )

        # Singleton list
        # Note: there might be other optimal ones when any of the matrices P_x,
        #       P_v, P_w are zero matrices.
        return [disturbances_xvw]

    def disturbance_distance(
            self,
            disturbances_xvw_1: DisturbancesXVW,
            disturbances_xvw_2: DisturbancesXVW,
        ) -> float:
        """
        Compute the distance between two disturbances sets (x, v, w) that are
        stationary zero-mean Gaussian distributions.

        Args:
            disturbances_xvw_1: First `DisturbancesXVW` instance.
            disturbances_xvw_2: Second `DisturbancesXVW` instance.

        Returns:
            distance: `float` sum of the covariance-matrix distances.
        """
        x_1, v_1, w_1 = self.check_disturbances_assumptions(disturbances_xvw_1)
        x_2, v_2, w_2 = self.check_disturbances_assumptions(disturbances_xvw_2)

        return float(np.linalg.norm(x_1.cov - x_2.cov) + \
                     np.linalg.norm(v_1.cov - v_2.cov) + \
                     np.linalg.norm(w_1.cov - w_2.cov))

    def _adapt_grid_parameters(
            self,
            grid_params: Optional[dict[str, int]] = None,
        ) -> dict[str, int] | None:
        """
        Adapt the grid search parameters by enforcing `N_v_loc` and `N_w_loc`
        to be equal to 1. This effectively constrains the disturbances means to
        be equal to the reference distributions means, in this case 0.

        Optional Args:
            grid_params: `dict[str, int]` containing the grid-search
                         parameters.

        Returns:
            grid_params: Adapted grid-search parameters, or `None` when no
                         parameters were supplied.
        """
        if grid_params is None:
            grid_params = self.default_grid_params
            grid_params = self._adapt_grid_parameters(grid_params)
            return None

        if "N_v_loc" in grid_params or "N_w_loc" in grid_params:
            raise ValueError(
                "The number of grid points `N_v_loc` or `N_w_loc` must not "
                "be specified since, by the definition of "
                "`DRLinearZeroMeanGaussianGame`, the allowed disturbances are "
                "assumed to be zero-mean Gaussian distributions. Note that "
                "internally the `N_v_loc` and `N_w_loc` parameters are set to "
                "1."
            )

        # Set `N_v_loc` and `N_w_loc` to 1
        grid_params = grid_params.copy()
        grid_params["N_v_loc"] = 1
        grid_params["N_w_loc"] = 1
        return grid_params

    @overload
    def best_disturbances_v_w_responses_to_policy_via_grid_search(
            self,
            policy: Controller,
            *,
            grid_params: Optional[dict[str, int]] = ...,
            return_grid_search_results: Literal[False] = False,
        ) -> list[tuple[Normal, Normal]]: ...

    @overload
    def best_disturbances_v_w_responses_to_policy_via_grid_search(
            self,
            policy: Controller,
            *,
            grid_params: Optional[dict[str, int]] = ...,
            return_grid_search_results: Literal[True],
        ) -> tuple[tuple[Normal, Normal], float, NDArray]: ...

    def best_disturbances_v_w_responses_to_policy_via_grid_search(
            self,
            policy: Controller,
            *,
            grid_params: Optional[dict[str, int]] = None,
            return_grid_search_results: bool = False,
        ) -> list[tuple[Normal, Normal]] | \
             tuple[tuple[Normal, Normal], float, NDArray]:
        """
        Solve the best-response to a given policy problem using a grid search
        over the disturbances. In other words, the method computes the worst-
        case disturbances that maximize the expected cost for the given policy.

        Args:
            policy: `Controller` for which to compute the best response.

        Optional Args:
            grid_params: `dict[str, int]` containing the grid-search parameters.
            return_grid_search_results: `bool` if True, return the grid search
                                        results. Default is False.

        Returns:
            disturbances_v_w: Best-response process and measurement
                              distributions.
            expected_cost: `float` maximum expected cost, returned when
                           `return_grid_search_results` is True.
            cost_grid: `NDArray` cost grid, returned when
                       `return_grid_search_results` is True.

        Note:
            1. `grid_params` contains the number of points parametrizing the
               disturbances and must define `N_v_loc`, `N_v_cov_eig`,
               `N_v_cov_theta`, `N_w_loc`, `N_w_cov_eig`, and `N_w_cov_theta`.
            2. Each value must be a strictly positive integer (>0).
            3. `N_v_loc`, `N_v_cov_eig`, `N_w_loc`, and `N_w_cov_eig` must be
               odd so that the reference disturbances are included in the grid
               search.
        """
        grid_params = self._adapt_grid_parameters(grid_params)
        return super()\
            .best_disturbances_v_w_responses_to_policy_via_grid_search(
                policy,
                grid_params=grid_params,
                return_grid_search_results=return_grid_search_results
            )

    def as_nonstationary_game(
            self,
        ) -> DRLinearZeroMeanGaussianGame:
        """
        Convert the game to a nonstationary `DRLinearZeroMeanGaussianGame`.

        Returns:
            game: Equivalent nonstationary `DRLinearZeroMeanGaussianGame`.
        """
        # Note: self.r_v_t_bound = lambda t: self.r_v_bound
        return DRLinearZeroMeanGaussianGame(
            system=self.system,
            xvw_reference=self.xvw_reference,
            r_x_bound=self.r_x_bound,
            r_v_t_bound=self.r_v_t_bound,
            r_w_t_bound=self.r_w_t_bound,
        )

    @overload
    def solve_max_min_via_grid_search(
            self,
            *,
            grid_params: Optional[dict[str, int]] = ...,
            return_grid_search_results: Literal[False] = False,
        ) -> tuple[Normal, Normal]: ...

    @overload
    def solve_max_min_via_grid_search(
            self,
            *,
            grid_params: Optional[dict[str, int]] = ...,
            return_grid_search_results: Literal[True],
        ) -> tuple[tuple[Normal, Normal], float, NDArray]: ...

    def solve_max_min_via_grid_search(
            self,
            *,
            grid_params: Optional[dict[str, int]] = None,
            return_grid_search_results: bool = False,
        ) -> tuple[Normal, Normal] | \
             tuple[tuple[Normal, Normal], float, NDArray]:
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
        """
        grid_params = self._adapt_grid_parameters(grid_params)
        return super().solve_max_min_via_grid_search(
            grid_params=grid_params,
            return_grid_search_results=return_grid_search_results
        )

    @overload
    def solve_max_min_via_frank_wolfe(
            self,
            *,
            title: str = ...,
            output_html: Path | str = ...,
            disturbances_xvw_init: Optional[DisturbancesXVW] = ...,
            max_num_iterations: int = ...,
            return_details: Literal[False] = False,
            visualize: bool = ...,
            stop_with_upper_bound: bool = ...,
            stop_with_upper_bound_rtol: float = ...,
            step_size: STEP_SIZES = ...,
        ) -> tuple[LQGZeroMeanController,
                   StationaryZeroMeanNormalDisturbancesXVW]: ...

    @overload
    def solve_max_min_via_frank_wolfe(
            self,
            *,
            title: str = ...,
            output_html: Path | str = ...,
            disturbances_xvw_init: Optional[DisturbancesXVW] = ...,
            max_num_iterations: int = ...,
            return_details: Literal[True],
            visualize: bool = ...,
            stop_with_upper_bound: bool = ...,
            stop_with_upper_bound_rtol: float = ...,
            step_size: STEP_SIZES = ...,
        ) -> tuple[LQGZeroMeanController,
                   StationaryZeroMeanNormalDisturbancesXVW,
                    tuple[
                        Sequence[LQGZeroMeanController],
                        Sequence[ZeroMeanNormalDisturbancesXVW],
                        list[float], list[float],
                        BestResponseIterations
                    ]
             ]: ...

    def solve_max_min_via_frank_wolfe(
            self,
            *,
            title: str = "Frank-Wolfe",
            output_html: Path | str = OUT_FOLDER / "frank_wolfe.html",
            disturbances_xvw_init: Optional[DisturbancesXVW] = None,
            max_num_iterations: int = 25,
            return_details: bool = False,
            visualize: bool = False,
            stop_with_upper_bound: bool = True,
            stop_with_upper_bound_rtol: float = 1e-3,
            step_size: STEP_SIZES = "frank_wolfe",
        ) -> tuple[LQGZeroMeanController,
                   StationaryZeroMeanNormalDisturbancesXVW] | \
             tuple[LQGZeroMeanController,
                   StationaryZeroMeanNormalDisturbancesXVW,
                    tuple[
                        Sequence[LQGZeroMeanController],
                        Sequence[ZeroMeanNormalDisturbancesXVW],
                        list[float], list[float],
                        BestResponseIterations
                    ]
             ]:
        """
        Solve the max-min problem using the Frank-Wolfe algorithm.

        Optional Args:
            title: `str` plot title.
            output_html: `Path` or `str` output path for the HTML plot.
            disturbances_xvw_init: `DisturbancesXVW` initial disturbances.
            max_num_iterations: `int` maximum number of iterations.
            return_details: `bool` indicating whether to return iteration
                            details.
            visualize: `bool` whether to generate a visualization.
            stop_with_upper_bound: `bool` indicating whether to stop when the
                                   upper-bound criterion is satisfied.
            stop_with_upper_bound_rtol: `float` relative tolerance for the
                                        upper-bound stopping criterion.
            step_size: `STEP_SIZES` step-size rule.

        Returns:
            policy: Optimal `LQGZeroMeanController`.
            disturbances_xvw: Worst-case
                              `StationaryZeroMeanNormalDisturbancesXVW`.

        Optional Returns:
            details: Iteration details.
        """
        # Step size function
        step_size_fct = get_step_size_function(step_size)

        # Details to return if `return_details` is True
        disturbances: list[StationaryZeroMeanNormalDisturbancesXVW] = []
        policies: list[LQGZeroMeanController] = []
        expected_costs: list[float] = []
        upper_bounds: list[float] = []

        # Initial estimate
        if disturbances_xvw_init is None:
            xvw_init = self.xvw_reference
        elif isinstance(disturbances_xvw_init,
                        StationaryZeroMeanNormalDisturbancesXVW):
            xvw_init = disturbances_xvw_init
        else:
            raise TypeError(
                "If provided, the initial disturbances "
                "`disturbances_xvw_init` must be a "
                "`ZeroMeanNormalDisturbancesXVW` instance."
            )

        # Optimization variables initialization
        xvw = xvw_init

        # Iteration counter
        k = 0

        pbar = tqdm(desc="Frank-Wolfe", total=max_num_iterations)
        while True:
            # Compute optimal affine controller (U, q)
            system_v_w = LinearZeroMeanGaussianSystem.copy_with_disturbances(
                    self.system, v_t=xvw.v_t, w_t=xvw.w_t,
                )
            lqg = LQGZeroMeanController(system_v_w, xvw.x)

            # Compute expected cost
            expected_cost = self.expected_cost(lqg, xvw)
            expected_cost_dp = lqg.analytical_expected_cost()
            if not np.isclose(expected_cost, expected_cost_dp, rtol=1e-4):
                logger.warning(
                    f"Expected cost mismatch: {expected_cost:.2e} vs "
                    f"{expected_cost_dp:.2e}. This might indicate numerical "
                    f"instabilities."
                )
            if return_details or visualize or stop_with_upper_bound:
                disturbances.append(xvw)
                policies.append(lqg)
                expected_costs.append(expected_cost)

            # Iteration stop condition
            if k >= max_num_iterations:
                break
            if stop_with_upper_bound and len(upper_bounds) > 0 and \
               upper_bounds[-1] <= expected_costs[-2] * \
                   (1 + stop_with_upper_bound_rtol) + 1e-8:
                logger.info(
                    f"Stopping Frank-Wolfe algorithm at iteration {k} "
                    f"due to the upper bound condition."
                )
                break

            # Maximize the linearized expected cost function for the
            # disturbances covariances (v_cov, w_cov).
            # Note: returns substitute disturbances when maximizer is arbitrary
            # Note: computes policy matrices again after `expected_cost()`,
            #       could be optimized (TODO).
            xvw_max = self.best_disturbances_responses_to_policy(
                policy=lqg, optimal_substitute_xvw=xvw
            )[0]

            # Upper bound if details are requested
            # Note: matrices computed again, could be optimized (TODO).
            upper_bound = self.expected_cost(lqg, xvw_max)
            if return_details or visualize or stop_with_upper_bound:
                upper_bounds.append(upper_bound)

            # Update disturbances covariances
            alpha_k = step_size_fct(k)
            x_cov = xvw.x.cov + alpha_k * (xvw_max.x.cov - xvw.x.cov)
            v_cov = xvw.v.cov + alpha_k * (xvw_max.v.cov - xvw.v.cov)
            w_cov = xvw.w.cov + alpha_k * (xvw_max.w.cov - xvw.w.cov)

            # Build updated disturbances object
            xvw = StationaryZeroMeanNormalDisturbancesXVW(
                x_cov=x_cov, v_cov=v_cov, w_cov=w_cov, T=self.T,
            )

            # Increment iteration counter
            k += 1
            pbar.update(1)
            pbar.set_postfix({
                "cost": f"{expected_cost:.2e}",
                "gap": f"{upper_bound - expected_cost:.2e}",
            })

        pbar.close()

        # Final policy and disturbances
        disturbances_xvw = xvw
        policy = lqg

        # Verify Nash equilibrium
        is_nash, J_low, J_high = self.is_nash(
            policy, disturbances_xvw, return_payoffs=True
        )
        if is_nash:
            logger.info(
                f"It appears that the Frank-Wolfe algorithm has successfully "
                "converged to a Nash equilibrium:\n"
                f"  - Best policy response to disturbances: {J_low:.2f}\n"
                f"  - Best disturbances response to policy: {J_high:.2f}"
            )
        else:
            logger.warning(
                f"It appears that the Frank-Wolfe algorithm did "
                f"not converge to a Nash equilibrium:\n"
                f"  - Best policy response to disturbances: {J_low:.2f}\n"
                f"  - Best disturbances response to policy: {J_high:.2f}"
            )

        # Visualize the results if requested
        if visualize:
            self._visualize_frank_wolfe(
                title=title,
                output_html=output_html,
                disturbances=disturbances,
                expected_costs=expected_costs,
                upper_bounds=upper_bounds,
                optimal_policy=policy,
                nash_results=(is_nash, J_low, J_high),
            )

        if return_details:
            # Build BestResponseIterations for Frank-Wolfe
            bri = BestResponseIterations[
                LQGZeroMeanController, StationaryZeroMeanNormalDisturbancesXVW]\
                    (order="yx")

            # Note: the last disturbance will be missing, since no corresponding
            #       policy is computed for it.
            bri.append(
                x=policies[0],
                y=disturbances[0],
                intermediate_payoff=None,
                final_payoff=expected_costs[0],
                order="yx",
            )
            for i in range(1, len(disturbances)-1):
                bri.append(
                    x=policies[i],
                    y=disturbances[i],
                    intermediate_payoff=self.expected_cost(
                        policies[i-1], disturbances[i]
                    ),
                    final_payoff=expected_costs[i],
                    order="yx",
                )
            return policy, disturbances_xvw, \
                   (policies, disturbances, expected_costs, upper_bounds, bri)
        return policy, disturbances_xvw

    def _solve_max_min_via_frank_wolfe_vanilla(
            self,
            *,
            title: str = "Frank-Wolfe",
            output_html: Path | str = OUT_FOLDER / "frank_wolfe.html",
            disturbances_xvw_init: Optional[DisturbancesXVW] = None,
            max_num_iterations: int = 25,
            return_details: bool = False,
            visualize: bool = True,
            stop_with_upper_bound: bool = True,
            stop_with_upper_bound_rtol: float = 1e-3,
            step_size: STEP_SIZES = "frank_wolfe",
        ) -> tuple[LQGZeroMeanController,
                   StationaryZeroMeanNormalDisturbancesXVW] | \
             tuple[LQGZeroMeanController,
                   StationaryZeroMeanNormalDisturbancesXVW,
                   tuple[Sequence[StationaryZeroMeanNormalDisturbancesXVW],
                         list[float], list[float]]]:
        """
        Solve the max-min problem using the Frank-Wolfe algorithm.

        Optional Args:
            title: `str` plot title.
            output_html: `Path` or `str` output path for the HTML plot.
            disturbances_xvw_init: `DisturbancesXVW` initial disturbances.
            max_num_iterations: `int` maximum number of iterations.
            return_details: `bool` indicating whether to return iteration
                            details.
            visualize: `bool` indicating whether to generate a visualization.
            stop_with_upper_bound: `bool` indicating whether to stop when the
                                   upper-bound criterion is satisfied.
            stop_with_upper_bound_rtol: `float` relative tolerance for the
                                        upper-bound stopping criterion.
            step_size: `STEP_SIZES` step-size rule.

        Returns:
            policy: Optimal `LQGZeroMeanController`.
            disturbances_xvw: Worst-case
                              `StationaryZeroMeanNormalDisturbancesXVW`.
            details: Iteration details, returned when `return_details` is True.

        Note:
            This is the original Frank-Wolfe implementation and may be
            consolidated with the nonstationary implementation in the future.
        """
        # Step size function
        step_size_fct = get_step_size_function(step_size)

        # Details to return if `return_details` is True
        disturbances: list[StationaryZeroMeanNormalDisturbancesXVW] = []
        expected_costs: list[float] = []
        upper_bounds: list[float] = []

        # Initial estimate
        if disturbances_xvw_init is None:
            xvw_init = self.xvw_reference
        elif isinstance(disturbances_xvw_init,
                        StationaryZeroMeanNormalDisturbancesXVW):
            xvw_init = disturbances_xvw_init
        else:
            raise TypeError(
                "If provided, the initial disturbances "
                "`disturbances_xvw_init` must be a "
                "`ZeroMeanNormalDisturbancesXVW` instance."
            )

        # Optimization variables initialization
        xvw = xvw_init

        # Iteration counter
        k = 0

        while True:

            # Compute optimal affine controller (U, q)
            system_v_w = \
                LinearZeroMeanGaussianSystem.copy_with_disturbances(
                    self.system,
                    v_t=xvw.v_t,
                    w_t=xvw.w_t,
                )
            lqg = LQGZeroMeanController(system_v_w, xvw.x)

            # Build disturbances to compute expected cost if requested
            if return_details or visualize or stop_with_upper_bound:
                disturbances.append(xvw)
                expected_costs.append(self.expected_cost(lqg, xvw))

            # Iteration stop condition
            if k >= max_num_iterations:
                break
            if stop_with_upper_bound and len(upper_bounds) > 0 and \
               upper_bounds[-1] <= expected_costs[-2] * \
                   (1 + stop_with_upper_bound_rtol) + 1e-8:
                logger.info(
                    f"Stopping Frank-Wolfe algorithm at iteration {k} "
                    f"due to the upper bound condition."
                )
                break

            # Compute derivative via Danskin's theorem
            P_x, P_v, P_w = self.compute_policy_P_stationary_matrices(lqg)

            # Maximize the linearized expected cost function for the
            # disturbances covariances (v_cov, w_cov).
            # Solve SDP problem under Gelbrich distance constraints
            # Note: alternatively, we could use the best disturbances response
            #       to the given policy to compute this maximum.
            x_cov_max = solve_sdp_optimization_gelbrich_general(
                P=P_x,
                cov_reference=self.x_reference.cov,
                r=self.r_x_bound,
                cov_optimal_substitute=xvw.x.cov,
            )
            v_cov_max = solve_sdp_optimization_gelbrich_general(
                P=P_v,
                cov_reference=self.v_reference.cov,
                r=self.r_v_bound,
                cov_optimal_substitute=xvw.v.cov,
            )
            w_cov_max = solve_sdp_optimization_gelbrich_general(
                P=P_w,
                cov_reference=self.w_reference.cov,
                r=self.r_w_bound,
                cov_optimal_substitute=xvw.w.cov,
            )

            # Upper bound if requested
            if return_details or visualize or stop_with_upper_bound:
                upper_bound = expected_costs[-1] + \
                              np.trace(P_x @ (x_cov_max - xvw.x.cov)) + \
                              np.trace(P_v @ (v_cov_max - xvw.v.cov)) + \
                              np.trace(P_w @ (w_cov_max - xvw.w.cov))
                upper_bounds.append(upper_bound)

            # Update disturbances covariances
            alpha_k = step_size_fct(k)
            x_cov = xvw.x.cov + alpha_k * (x_cov_max - xvw.x.cov)
            v_cov = xvw.v.cov + alpha_k * (v_cov_max - xvw.v.cov)
            w_cov = xvw.w.cov + alpha_k * (w_cov_max - xvw.w.cov)

            xvw = StationaryZeroMeanNormalDisturbancesXVW(
                x_cov=x_cov,
                v_cov=v_cov,
                w_cov=w_cov,
                T=self.T,
            )

            # Increment iteration counter
            k += 1

        # Final policy and disturbances
        disturbances_xvw = xvw
        policy = lqg

        # Verify Nash equilibrium
        is_nash, J_low, J_high = self.is_nash(
            policy, disturbances_xvw, return_payoffs=True
        )
        if is_nash:
            logger.info(
                f"It appears that the Frank-Wolfe algorithm has successfully "
                "converged to a Nash equilibrium:\n"
                f"  - Best policy response to disturbances: {J_low:.2f}\n"
                f"  - Best disturbances response to policy: {J_high:.2f}"
            )
        else:
            logger.warning(
                f"It appears that the Frank-Wolfe algorithm did "
                f"not converge to a Nash equilibrium:\n"
                f"  - Best policy response to disturbances: {J_low:.2f}\n"
                f"  - Best disturbances response to policy: {J_high:.2f}"
            )

        # Visualize the results if requested
        if visualize:
            self._visualize_frank_wolfe(
                title=title,
                output_html=output_html,
                disturbances=disturbances,
                expected_costs=expected_costs,
                upper_bounds=upper_bounds,
                optimal_policy=policy,
                nash_results=(is_nash, J_low, J_high),
            )

        if return_details:
            return policy, disturbances_xvw, \
                   (disturbances, expected_costs, upper_bounds)
        return policy, disturbances_xvw

    def _visualize_frank_wolfe(
            self,
            title: str,
            output_html: Path | str,
            disturbances: Sequence[DisturbancesXVW],
            expected_costs: list[float],
            upper_bounds: list[float],
            optimal_policy: HistoryAffineController,
            nash_results: tuple[bool, float, float]
        ) -> None:
        """
        Visualize the Frank-Wolfe algorithm results.

        Args:
            title: `str` plot title.
            output_html: `Path` or `str` output path for the HTML plot.
            disturbances: Sequence of `DisturbancesXVW` iterates.
            expected_costs: `list[float]` expected-cost iterates.
            upper_bounds: `list[float]` upper-bound iterates.
            optimal_policy: `HistoryAffineController` final policy.
            nash_results: Tuple containing the Nash-equilibrium indicator and
                          the lower and upper payoff bounds.
        """
        if not all(isinstance(d, StationaryZeroMeanNormalDisturbancesXVW)
                   for d in disturbances):
            raise TypeError(
                "The disturbances must be a sequence of "
                "`StationaryZeroMeanNormalDisturbancesXVW` instances."
            )
        disturbances = cast(Sequence[StationaryZeroMeanNormalDisturbancesXVW],
                            disturbances)

        # Unpack disturbances
        xs, vs, ws = map(list, zip(*disturbances))

        # Initial state x
        subplot_graph_x, subplot_evolution_x = \
            vis.disturbance_evolution_plotly_plots(
                xs, self.x_reference, self.r_x_bound, "x", r"\mathrm{x}",
                r"$\text{Initial state } x$",
                vis.COLOR_INITIAL_STATE,
            )

        # Process disturbance v
        subplot_graph_v, subplot_evolution_v = \
            vis.disturbance_evolution_plotly_plots(
                vs, self.v_reference, self.r_v_bound, "v", "v",
                r"$\text{Process disturbance } v$",
                vis.COLOR_PROCESS,
            )

        # Measurement disturbance w
        subplot_graph_w, subplot_evolution_w = \
            vis.disturbance_evolution_plotly_plots(
                ws, self.w_reference, self.r_w_bound, "w", "w",
                r"$\text{Measurement disturbance } w$",
                vis.COLOR_MEASUREMENT,
            )

        # Expected cost
        subplot_cost, subplot_convergence_gap = vis.cost_evolution_plotly_plot(
            expected_costs, upper_bounds=upper_bounds, return_gap_plot=True,
        )

        # Game description table
        system_description = vis.game_description_plotly_table(self)

        # Unpack Nash equilibrium results
        is_nash, J_low, J_high = nash_results

        # Results
        values = [
            r"$\text{Expected cost } J^\ast: \quad " + \
            f"{expected_costs[-1]:.2f}$",
            r"$\text{Upper bound on } J^\ast: \quad " + \
            f"{upper_bounds[-1]:.2f}$",
        ]
        values.extend([
            r"$\text{The pair } (\pi^\ast, \mathbb P^\ast) \text{ " + \
            ("appears " if is_nash else r"does NOT appear ") + \
            r"to be a Nash equilibrium.}$",
            r"$\quad\text{ - Best policy response to disturbances:} " + \
            r"\quad \textrm{min}_{\pi} J(\pi, \mathbb P^\ast) = J^\ast = " + \
            rf"{J_low:.2f}$",
            r"$\quad\text{ - Best disturbances response to policy:} " +
            r"\quad \textrm{max}_{\mathbb P} J(\pi^\ast, \mathbb P) = " + \
            rf"{J_high:.2f}$",
        ])
        values.extend([
            r"$\text{Policy } \pi^\ast :$",
            r"$\quad" + optimal_policy.latex(decimals=2, max_dim=20)[1:]
        ])
        values.append(
            r"$\text{Disturbances } \mathbb P^\ast :$"
        )
        values.extend(
            disturbances[-1].latex_list(
                max_dim=10, superscript=r"\ast", num_quad_space=1
            )
        )

        results = go.Table(
            header=dict(values=[""], fill_color="white", line_color="white"),
            cells=dict(
                values=[values],
                align="left",
                font=dict(size=16),
                fill_color="white",
                line_color="white"
            )
        )

        # Plot layout
        plot = [
            [
                subplot_graph_x, subplot_evolution_x,
            ],
            [
                subplot_graph_v, subplot_evolution_v,
            ],
            [
                subplot_graph_w, subplot_evolution_w,
            ],
            [
                subplot_cost,
                {
                    "title": r"$\text{System and parameters}$",
                    "traces": system_description,
                    "rowspan": 2,
                }
            ],
            [
                subplot_convergence_gap,
                None,
            ],
            [
                {
                    "title": r"$\text{Frank-Wolfe results}$",
                    "traces": results,
                    "colspan": 2,
                    "rowspan": 3,
                }
            ]
        ]

        # Build plot
        build_plotly_plot(
            plot=plot,
            title=title,
            output_html=output_html,
            open_browser=False,
            hover_mode="closest",
        )

    def solve_min_max(self) -> \
        tuple[HistoryAffineController, StationaryZeroMeanNormalDisturbancesXVW]:
        """
        Solve the min-max problem for the game.

        Returns:
            policy: `HistoryAffineController` the optimal linear policy without
                    affine terms (i.e., `q=0`) that minimizes the expected cost
                    against the worst-case disturbances.
            disturbances_xvw: `StationaryZeroMeanNormalDisturbancesXVW` the
                              worst-case stationary zero-mean Gaussian
                              disturbances that maximize the expected cost
                              against the optimal policy.

        Note:
            1. The max-min problem is first solved with the Frank-Wolfe
               algorithm.
            2. The optimal measurement-noise covariance from the outer
               maximization is required to be positive definite.
            3. Positive definiteness makes the policy from the inner
               minimization unique.
            4. Nash-equilibrium existence and uniqueness of the inner minimizer
               allow the minimum and maximum to be interchanged.
            5. The worst-case disturbances are not necessarily unique.
        """
        # Solve max-min problem via Frank-Wolfe algorithm
        policy, disturbances_xvw = \
            self.solve_max_min_via_frank_wolfe(visualize=False)

        # Verify positive definiteness of the measurement noise covariance
        if not np.linalg.eigvalsh(disturbances_xvw.w.cov).min() > 1e-8:
            raise ValueError(
                "The optimal measurement noise covariance matrix must be "
                "positive definite. If not, the inner policy minimizer "
                "is not unique and the max-min solution can't be used as "
                "a min-max solution."
            )

        # Return min-max solution
        return policy, disturbances_xvw
