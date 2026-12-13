# Typing
from typing import Sequence, Optional

# NumPy
import numpy as np

# SymPy
import sympy as sp

# SciPy
from scipy.optimize import minimize, brute

# DR-LQG
from drlqg.systems import LinearGaussianSystem
from drlqg.controllers import HistoryAffineController, Controller
from drlqg.distributions import Normal
from drlqg.disturbances import StationaryNormalDisturbancesXVW
from drlqg.game.affine_gaussian import DRAffineGaussianGame
from drlqg.game.affine_stationary_gaussian import \
    DRAffineStationaryGaussianGame

# Utils
from alutils.symbolic import quadratic_polynomial_Abc
from alutils import get_logger
logger = get_logger(__name__)


class DRAffineStationaryGaussian1DGame(DRAffineStationaryGaussianGame):
    """
    Special case of `DRAffineStationaryGaussianGame` where the process and
    measurement disturbances are both one-dimensional.

    Assumptions:
        1. The process and measurement disturbances are one-dimensional, i.e.,
           `n=1` and `p=1`.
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
        Initializes the one-dimensional stationary affine Gaussian game.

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
            1. The disturbances of the `system` are irrelevant.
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
            xvw_reference = StationaryNormalDisturbancesXVW(
                x=x_reference,
                v=v_reference,
                w=w_reference,
                T=system.T
            )

        super().__init__(
            system=system,
            xvw_reference=xvw_reference,
            r_x_bound=r_x_bound,
            r_v_bound=r_v_bound,
            r_w_bound=r_w_bound,
        )

        # 1-dimensional assumption
        if not self.n == 1 or not self.p == 1:
            raise ValueError(
                "The disturbances are assumed to be one-dimensional, i.e., "
                "`n=1` and `p=1`."
            )

    def best_disturbances_responses_to_policy(
            self,
            policy: Controller
        ) -> Sequence[StationaryNormalDisturbancesXVW]:
        """
        Compute one of the best Gaussian disturbances responses to the given
        affine policy by using a brute-force search followed by local
        refinement.

        Assumptions:
            1. The initial-state Wasserstein radius `r_x_bound` is zero.

        Args:
            policy: `HistoryAffineController` affine policy.

        Returns:
            disturbances_xvw: Singleton sequence containing a best-response
                              `StationaryNormalDisturbancesXVW` instance.

        Note:
            Multiple best responses can exist; this method returns only one.
        """
        if not self.r_x_bound == 0:
            raise NotImplementedError(
                "The `r_x_bound` must be 0 for the best disturbances "
                "responses to be computed. Please set `r_x_bound=0`."
            )

        # Verify policy assumptions: affine policy
        policy = self.check_policy_assumptions(policy)

        T = self.T

        # Grid search for the best response disturbances
        v_ref_mean, r_v = float(self.v_reference.mean[0]), self.r_v_bound
        w_ref_mean, r_w = float(self.w_reference.mean[0]), self.r_w_bound
        v_mean_bounds = (v_ref_mean - r_v, v_ref_mean + r_v)
        w_mean_bounds = (w_ref_mean - r_w, w_ref_mean + r_w)
        bounds = [v_mean_bounds, w_mean_bounds]

        # Expected negative cost depending on the disturbances to minimize
        def negative_cost(v_w_mean: tuple[float, float]) -> float:
            v, w = self._optimal_normal_from_v_w_mean(*v_w_mean)
            xvw = StationaryNormalDisturbancesXVW(self.x_reference, v, w, T)
            if not self.in_ambiguity_set(xvw, rtol=1e-4, atol=1e-4):
                raise ValueError(
                    "An unexpected error occurred. The disturbances are not "
                    "in the ambiguity set."
                )

            # System with disturbances v, w
            system_v_w = LinearGaussianSystem.copy_with_disturbances(
                self.system, v_t=xvw.v_t, w_t=xvw.w_t
            )

            # Compute cost
            cost = HistoryAffineController.analytical_expected_cost(
                policy, system_v_w, self.x_reference
            )

            # Return negative cost
            return -cost

        # Brute force search followed by a refinement to find the best `v`, `w`
        brute_v_w = brute(negative_cost, bounds, Ns=21, finish=None)
        result = minimize(negative_cost, tuple(brute_v_w),
                          method='L-BFGS-B', bounds=bounds)

        if not result.success:
            raise ValueError(
                "The optimization failed. The best response disturbances "
                "could not be computed."
            )

        # Unpack the best response disturbances
        v_w_mean = tuple(result.x)
        v, w = self._optimal_normal_from_v_w_mean(*v_w_mean)

        (P_x, P_v, P_w), (N_xx, N_vv, N_ww), (N_xv, N_xw, N_vw), \
            (n_x, n_v, n_w), c = \
                policy._analytical_expected_cost_P_N_n_stationary_matrices(
                    self.system
                )
        if np.allclose(P_w, 0) and np.allclose(N_ww, 0) and \
           np.allclose(N_xw, 0) and np.allclose(N_vw, 0) and \
           np.allclose(n_w, 0):
            logger.warning(
                "The expected cost is independent from the measurement "
                "disturbance `w`. Therefore, the best response `w` is not "
                "unique. Manually setting `w` to the zero-mean Gaussian "
                "distribution with maximum variance."
            )
            w = Normal(0, (self.w_reference.std + r_w)**2)
            w = w.to_ndarray_distribution()

        # Singleton list
        return [StationaryNormalDisturbancesXVW(self.x_reference, v, w, T)]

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

    def _optimal_normal_from_v_w_mean(
            self,
            v_mean: float, w_mean: float
        ) -> tuple[Normal, Normal]:
        """
        Given `v`'s and `w`'s means, compute the `Normal` distributions lying
        at the boundary of the ambiguity set on the "upper half arc".

        Args:
            v_mean: `float` process-disturbance mean.
            w_mean: `float` measurement-disturbance mean.

        Returns:
            v: `Normal` process-disturbance distribution on the upper boundary
               of its ambiguity set.
            w: `Normal` measurement-disturbance distribution on the upper
               boundary of its ambiguity set.
        """
        term_v = self.r_v_bound**2 - (v_mean - self.v_reference.mean.item())**2
        term_w = self.r_w_bound**2 - (w_mean - self.w_reference.mean.item())**2
        if term_v < 0:
            if term_v < -1e6:
                raise ValueError(
                    "The provided mean `v_mean` is too far from the "
                    "reference mean `v_reference.mean` to be in the "
                    "ambiguity set."
                )
            term_v = 0
        if term_w < 0:
            if term_w < -1e6:
                raise ValueError(
                    "The provided mean `w_mean` is too far from the "
                    "reference mean `w_reference.mean` to be in the "
                    "ambiguity set."
                )
            term_w = 0

        v_std = self.v_reference.std + np.sqrt(term_v)
        w_std = self.w_reference.std + np.sqrt(term_w)

        v = Normal(v_mean, v_std**2).to_ndarray_distribution()
        w = Normal(w_mean, w_std**2).to_ndarray_distribution()
        return v, w

    def symbolic_expected_cost(self) \
        -> tuple[sp.Matrix, sp.Matrix, sp.Expr,
                 sp.Symbol, sp.Symbol, sp.Symbol, sp.Symbol]:
        """
        Derives a symbolic expression for the expected cost of the game for an
        affine controller parametrized by variables `U_t_tau` and `q_t`, and
        Gaussian disturbances parametrized by variables `v`, `V`, `w` and `W`.

        It returns the variables `A`, `b` and `c` of the following quadratic
        expected cost expression:
            `1/2 x^T A x + b^T x + c`,
        where `x = (q_0, q_1, ..., U_0_0, U_1_0, U_1_1, ...)`.

        The variables `A`, `b` and `c` will include terms depending on the
        disturbance variables `v_bar`, `V`, `w_bar`, and `W`.

        Returns:
            A: `sp.Matrix` of shape `(T + T_tril, T + T_tril)`.
            b: `sp.Matrix` of shape `(T + T_tril, 1)`.
            c: Scalar `sp.Expr`.
            v_bar: `sp.Symbol` representing the process-noise mean.
            V: `sp.Symbol` representing the process-noise variance.
            w_bar: `sp.Symbol` representing the measurement-noise mean.
            W: `sp.Symbol` representing the measurement-noise variance.

        Warning:
            Symbolic computation is only supported only for horizons `T <= 4`.
        """
        # Computational limitations
        T = self.system.T
        if not T <= 4:
            raise NotImplementedError(
                "The expected cost expression is only implemented for "
                "systems with time horizon T <= 4."
            )

        # Disturbance variables
        v_bar = sp.symbols("v_bar")
        w_bar = sp.symbols("w_bar")
        V = sp.symbols("V", nonnegative=True)  # V >= 0
        W = sp.symbols("W", positive=True)  # W > 0

        # Controller variables
        q = sp.MatrixSymbol("q", T, 1)
        U = sp.MatrixSymbol("U", T, T)

        # System parameters
        x_0 = sp.Matrix(self.x_reference.mean[:, None])  # (1, 1)
        x_0_cov = sp.Matrix(self.x_reference.cov)
        L, G, H, B, C, Q, R = self.system.batch_LGHBCQR
        L, G, H, B, C, Q, R = map(sp.Matrix, (L, G, H, B, C, Q, R))

        # Cost matrices
        HQH_R = H.T @ Q @ H + R
        HUC_I = H @ U @ C + sp.eye(H.shape[0])
        HUC_I_G = HUC_I @ G
        HUC_I_L = HUC_I @ L
        UCG = U @ C @ G
        UCL = U @ C @ L

        F_1 = UCG.T @ R @ UCG + HUC_I_G.T @ Q @ HUC_I_G
        F_2 = U.T @ HQH_R @ U
        F_3 = 2 * (U.T @ HQH_R @ UCG + U.T @ H.T @ Q @ G)
        Hq_Lx = H @ q + L @ x_0
        f_1_T = 2 * Hq_Lx.T @ Q @ HUC_I_G + 2 * q.T @ R @ UCG
        f_2_T = 2 * Hq_Lx.T @ Q @ H @ U + 2 * q.T @ R @ U

        c = (q.T @ R @ q)[0, 0] + (Hq_Lx.T @ Q @ Hq_Lx)[0, 0] + \
            sp.trace(UCL.T @ R @ UCL @ x_0_cov).doit() + \
            sp.trace(HUC_I_L.T @ Q @ HUC_I_L @ x_0_cov).doit()

        # Cost for stationary disturbances
        def matrix_sum(M: sp.Matrix) -> sp.core.add.Add:
            return sum(M[i, j] for i in range(M.rows) for j in range(M.cols))

        G_1 = sp.trace(F_1).doit()
        G_3 = matrix_sum(F_1)
        H_1 = sp.trace(sp.Matrix(F_2)).doit()
        H_3 = matrix_sum(F_2)
        F = matrix_sum(F_3)
        g = matrix_sum(f_1_T)
        h = matrix_sum(f_2_T)

        # Expected cost expression
        J = G_1 * V + H_1 * W + \
            G_3 * v_bar**2 + H_3 * w_bar**2 + F * v_bar * w_bar + \
            g * v_bar + h * w_bar + c

        # Lower triangular matrix U parametrization
        T_tril = T * (T + 1) // 2
        U_tril = sp.MatrixSymbol("U_tril", T_tril, 1)
        U_subs = sp.zeros(T, T)
        for i in range(T):
            for j in range(i+1):
                U_subs[i, j] = U_tril[i * (i + 1) // 2 + j]

        # Substitute
        J = J.subs({U: U_subs})
        J = J.doit().expand()

        # Compute the polynomial coefficients
        A, b, c = quadratic_polynomial_Abc(J, (*q, *U_tril))

        return A, b, c, v_bar, V, w_bar, W

    def symbolic_max_min_analysis(self) -> None:
        """
        Performs a symbolic max-min analysis of the one-dimensional game.
        """

        logger.info("Starting symbolic max-min analysis...")

        # Compute the symbolic expected cost
        A, b, c, v_bar, V, w_bar, W = self.symbolic_expected_cost()

        logger.info(
            "The expected cost is given by 0.5 x^T A x + b.T x + c:\n"
            f"  - A =\n{A}\n"
            f"  - b = {b}\n"
            f"  - c = {c}\n"
            f"  where x = [q_0, q_1, ..., U_0_0, U_1_0, U_1_1, ...]\n"
        )

        # Compute the leading principal minors
        n = A.shape[0]
        lpm = [A[:t, :t].det() for t in range(1, n + 1)]
        logger.info(
            "Condition for optimal controller to be unique: A > 0 "
            "(pos. def.), with:\n"
            "".join(
                f"  - det(A[:{t+1}, :{t+1}]) = {det}\n"
                for t, det in enumerate(lpm)
            )
        )

        # Ensure uniqueness of the optimal controller
        if not all(det.is_positive for det in lpm):
            logger.info(
                "The optimal controller does not necessarily appear to be "
                "unique. Ending analysis..."
            )
            return
        logger.info("Assuming that W > 0, the optimal controller is unique.")

        # Compute the optimal affine controller
        Uq_opt = A.LUsolve(-b)
        Uq_opt = Uq_opt.expand()
        Uq_opt.simplify()
        logger.info(
            "The unique optimal controller is given by [q..., U...]:\n"
            f"{Uq_opt}\n"
        )

        # Substitute the optimal controller in the expected cost
        J = 0.5 * (Uq_opt.T @ A @ Uq_opt)[0, 0] + (b.T @ Uq_opt)[0, 0] + c
        J = J.simplify().simplify()
        logger.info(f"The optimal expected cost is then given by:\n{J}\n")

        # Analyze the resulting expected cost expression
        if w_bar in J.free_symbols:
            raise NotImplementedError(
                "The expected cost seems to depend on the measurement "
                "disturbance mean `w`. This case is not supported. "
                "Ending analysis..."
            )
        logger.info(
            "The expected cost is independent from the measurement "
            "disturbance mean `w` as expected."
        )

        dJ_dW = J.diff(W).simplify()
        logger.info(
            "The derivative of the expected cost w.r.t. to `W` is given "
            f"by:\n{dJ_dW}\n"
        )

        if dJ_dW == 0:
            logger.info(
                "The expected cost is independent from the measurement "
                "disturbance variance `W`. Thus, any measurement "
                "disturbance distribution is optimal."
            )
        elif dJ_dW.is_positive:
            logger.info(
                "The expected cost is increasing with the measurement "
                "disturbance variance `W`. Thus, the optimal "
                "measurement disturbance distribution is the one with "
                "maximum variance."
            )
        else:
            logger.warning(
                "Even though SymPy couldn't ensure that the maximum of "
                "the expected cost is reached at `W=W_max`, the analysis "
                "continues under this hypothesis. Please verify this "
                "assumption."
            )

        # Substitute an optimal measurement covariance
        W_max = (self.w_reference.std + self.r_w_bound)**2
        J = J.subs({W: W_max})
        J = J.simplify()
        logger.info(
            "After substituting the optimal measurement noise covariance, "
            f"`W=W_max`, the expected cost becomes:\n{J}\n"
        )

        logger.warning(
            "Please verify that an optimal process noise lies at the "
            "boundary of the ambiguity set. The analysis continues under "
            "this hypothesis."
        )

        r_v = self.r_v_bound
        V_ref = self.v_reference.cov.item()

        J = J.subs({v_bar: sp.sqrt(r_v**2 - (sp.sqrt(V) - sp.sqrt(V_ref))**2) })
        J = J.simplify()
        logger.info(
            "After parametrizing the boundary of the ambiguity set, the "
            f"expected cost becomes:\n{J}\n"
        )

        dJ_dV = J.diff(V).simplify()
        logger.info(
            "The derivative of the above expected cost w.r.t. to `V` is "
            f"given by:\n{dJ_dV}\n"
        )

        if dJ_dV.is_positive:
            logger.info(
                "The expected cost is increasing with the process "
                "disturbance variance `V` when the mean `v_bar` is chosen "
                "to be at the boundary of the ambiguity set. Thus, the "
                "optimal process disturbance distribution is the one with "
                "maximum variance."
            )
        else:
            logger.warning(
                "Even though SymPy couldn't ensure that the maximum of "
                "the expected cost is reached at `V=V_max`, the analysis "
                "continues under this hypothesis. Please verify this "
                "assumption."
            )

        # Substitute an/the optimal process covariance
        V_max = (self.v_reference.std + self.r_v_bound)**2
        J = J.subs({v_bar: 0, V: V_max})
        J = J.expand()
        J = J.simplify()

        logger.info(
            "After substituting the optimal process noise covariance, "
            f"`V=V_max` the expected cost becomes:\n{J}\n"
        )

        logger.info("End of symbolic max-min analysis.")
