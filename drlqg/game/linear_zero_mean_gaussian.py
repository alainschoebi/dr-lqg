# Typing
from typing import Optional, Callable, cast, Sequence, Literal, overload

# NumPy
import numpy as np

# Python
from pathlib import Path
from tqdm import tqdm

# Plotly
import plotly.graph_objects as go

# DR-LQG
from drlqg import Timestep
from drlqg.systems import LinearZeroMeanGaussianSystem
from drlqg.controllers import Controller, LQGZeroMeanController, \
    HistoryAffineController
from drlqg.distributions import Normal
from drlqg.disturbances import DisturbancesXVW, ZeroMeanNormalDisturbance, \
    ZeroMeanNormalDisturbancesXVW
from drlqg.minmax import BestResponseIterations
from drlqg.game.gelbrich_sdp import solve_sdp_optimization_gelbrich_general
from drlqg.game.affine_gaussian import DRAffineGaussianGame
from drlqg.game.utils import get_step_size_function, STEP_SIZES
import drlqg.visualization as vis
from drlqg.utils import OUT_FOLDER

# Utils
from alutils import get_logger
from alutils.plotly import build_plotly_plot
logger = get_logger(__name__)


class DRLinearZeroMeanGaussianGame(DRAffineGaussianGame):
    r"""
    Special case of `DRAffineGaussianGame` where the policies are restricted to
    linear policies without affine terms and the disturbances are restricted to
    zero-mean Gaussian distributions.

    Assumptions:
        1. The system is a `LinearZeroMeanGaussianSystem`.
        2. The policies are `HistoryAffineController` instances with `q=0`.
        3. The initial-state, process, and measurement reference distributions
           are zero-mean Gaussian distributions.
        4. The initial-state, process, and measurement disturbances are
           restricted to zero-mean Gaussian distributions.
    """

    def __init__(
            self,
            system: LinearZeroMeanGaussianSystem,
            *,
            x_reference: Optional[Normal] = None,
            v_t_reference: Optional[Callable[[Timestep], Normal] | \
                                    ZeroMeanNormalDisturbance] = None,
            w_t_reference: Optional[Callable[[Timestep], Normal] | \
                                    ZeroMeanNormalDisturbance] = None,
            xvw_reference: Optional[ZeroMeanNormalDisturbancesXVW] = None,
            r_x_bound: float,
            r_v_t_bound: Callable[[Timestep], float],
            r_w_t_bound: Callable[[Timestep], float],
        ):
        """
        Initializes the linear zero-mean Gaussian game.

        Args:
            system: `LinearZeroMeanGaussianSystem` to control.
            r_x_bound: `float` Wasserstein radius of the initial state.
            r_v_t_bound: Callable returning the process-disturbance Wasserstein
                         radius at each timestep.
            r_w_t_bound: Callable returning the measurement-disturbance
                         Wasserstein radius at each timestep.

        Partially Required Args:
            x_reference: `Normal` reference distribution of the initial state.
            v_t_reference: Callable or `ZeroMeanNormalDisturbance` defining the
                           process reference distributions.
            w_t_reference: Callable or `ZeroMeanNormalDisturbance` defining the
                           measurement reference distributions.
            xvw_reference: `ZeroMeanNormalDisturbancesXVW` containing the three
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
                    "If `xvw_reference` is not provided, then "
                    "`x_reference`, `v_t_reference`, and `w_t_reference` "
                    "must be provided."
                )
            xvw_reference = ZeroMeanNormalDisturbancesXVW(
                x=x_reference,
                v_t=v_t_reference,
                w_t=w_t_reference,
                T=system.T
            )

        if not isinstance(xvw_reference, ZeroMeanNormalDisturbancesXVW):
            raise TypeError(
                "The reference disturbances must be a "
                "`ZeroMeanNormalDisturbancesXVW` instance."
            )

        # Assumptions
        if not isinstance(system, LinearZeroMeanGaussianSystem):
            raise TypeError(
                "The system must be a `LinearZeroMeanGaussianSystem`."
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
    def system(self) -> LinearZeroMeanGaussianSystem:
        """
        `LinearZeroMeanGaussianSystem`: the controlled system of the game.
        """
        return cast(LinearZeroMeanGaussianSystem, super().system)

    @property
    def xvw_reference(self) -> ZeroMeanNormalDisturbancesXVW:
        """
        `ZeroMeanNormalDisturbancesXVW`: the zero-mean Gaussian reference
        disturbances of the game.
        """
        return cast(ZeroMeanNormalDisturbancesXVW, super().xvw_reference)

    def check_policy_assumptions(self, policy: Controller) \
        -> HistoryAffineController:
        """
        Verify that policy is a linear controller without affine terms.

        Args:
            policy: `Controller` to verify.

        Returns:
            policy: The verified `HistoryAffineController` with `q=0`.

        Note:
            The zero affine term is consistent with the zero-mean setting.
        """
        # Ascertain that the policy is an affine controller
        super().check_policy_assumptions(policy)

        # Ascertain that the policy is a linear controller without affine terms
        # Note: here we again assume that the initial state is zero
        if not isinstance(policy, HistoryAffineController) or \
           not np.all(policy.q == 0):
                raise ValueError(
                    "Only linear policies without an affine term are "
                    "supported for the best response."
                )
        return policy

    def check_disturbances_assumptions(
            self,
            disturbances_xvw: DisturbancesXVW
        ) -> ZeroMeanNormalDisturbancesXVW:
        """
        Verify that the disturbances are zero-mean `Normal` distributions.

        Args:
            disturbances_xvw: `DisturbancesXVW` to verify.

        Returns:
            disturbances_xvw: The verified `ZeroMeanNormalDisturbancesXVW`
                              instance.
        """
        super().check_disturbances_assumptions(disturbances_xvw)

        if not isinstance(disturbances_xvw, ZeroMeanNormalDisturbancesXVW):
            raise ValueError(
                "The disturbances are assumed to be zero-mean `Normal` "
                "distributions."
            )
        return disturbances_xvw

    def disturbance_distance(
            self,
            disturbances_xvw_1: DisturbancesXVW,
            disturbances_xvw_2: DisturbancesXVW,
        ) -> float:
        """
        Compute the distance between two sets of zero-mean Gaussian
        disturbances.

        Args:
            disturbances_xvw_1: First `DisturbancesXVW` instance.
            disturbances_xvw_2: Second `DisturbancesXVW` instance.

        Returns:
            distance: `float` sum of the covariance-array distances.
        """
        x_1, v_t_1, w_t_1 = \
            self.check_disturbances_assumptions(disturbances_xvw_1).unpack()
        x_2, v_t_2, w_t_2 = \
            self.check_disturbances_assumptions(disturbances_xvw_2).unpack()

        return float(
            np.linalg.norm(x_1.cov - x_2.cov) +
            np.linalg.norm(v_t_1.cov_array() - v_t_2.cov_array()) +
            np.linalg.norm(w_t_1.cov_array() - w_t_2.cov_array())
        )

    def best_disturbances_responses_to_policy(
            self, policy: Controller,
            *,
            optimal_substitute_xvw:\
                Optional[ZeroMeanNormalDisturbancesXVW] = None,
        ) -> Sequence[ZeroMeanNormalDisturbancesXVW]:
        """
        Computes the best zero-mean Gaussian disturbances response to a linear
        policy.

        Args:
            policy: `Controller` for which to compute the best response.

        Optional Args:
            optimal_substitute_xvw: `ZeroMeanNormalDisturbancesXVW` used when a
                                    best response is not unique.

        Returns:
            disturbances_xvw: `Sequence[ZeroMeanNormalDisturbancesXVW]`
                              containing the best response.

        Note:
            The returned sequence contains a single response.
        """

        # Policy assumptions: linear controller without affine terms
        policy = self.check_policy_assumptions(policy)

        # Compute matrices P_x, P_v, P_w
        P_x, P_v, P_w = self.compute_policy_P_diag_matrices(policy)

        # Optimal substitute check
        opt_sub = optimal_substitute_xvw
        if opt_sub is not None and \
           not isinstance(opt_sub, ZeroMeanNormalDisturbancesXVW):
            raise TypeError(
                "If provided, the `optimal_substitute_xvw` must be a "
                "`ZeroMeanNormalDisturbancesXVW` instance."
            )

        # Solve the Gelbrich SDP optimization problem for the disturbances
        x_cov = solve_sdp_optimization_gelbrich_general(
            P_x, self.x_reference.cov, self.r_x_bound,
            cov_optimal_substitute=opt_sub.x.cov if opt_sub else None
        )

        n, m, p, T = self.dim
        v_t_cov = np.zeros((T, n, n)) # (T, n, n)
        w_t_cov = np.zeros((T, p, p)) # (T, p, p)
        for t in range(T):
            v_t_cov[t] = solve_sdp_optimization_gelbrich_general(
                P=P_v[t],
                cov_reference=self.v_t_reference(t).cov,
                r=self.r_v_t_bound(t),
                cov_optimal_substitute=opt_sub.v_t(t).cov if opt_sub else None
            )
            w_t_cov[t] = solve_sdp_optimization_gelbrich_general(
                P=P_w[t],
                cov_reference=self.w_t_reference(t).cov,
                r=self.r_w_t_bound(t),
                cov_optimal_substitute=opt_sub.w_t(t).cov if opt_sub else None
            )

        # Build the best-response disturbances
        disturbances_xvw = ZeroMeanNormalDisturbancesXVW(
            x_cov=x_cov,
            v_t_cov=lambda t: v_t_cov[t],
            w_t_cov=lambda t: w_t_cov[t],
            T=T
        )

        # Singleton list
        # Note: there might be other optimal ones when any of the matrices P_x,
        #       P_v, P_w are zero matrices.
        return [disturbances_xvw]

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
        ) -> tuple[HistoryAffineController, ZeroMeanNormalDisturbancesXVW]: ...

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
        ) -> tuple[HistoryAffineController, ZeroMeanNormalDisturbancesXVW,
                    tuple[
                        Sequence[LQGZeroMeanController],
                        Sequence[ZeroMeanNormalDisturbancesXVW],
                        list[float], list[float],
                        BestResponseIterations[LQGZeroMeanController,
                                               ZeroMeanNormalDisturbancesXVW]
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
            visualize: bool = True,
            stop_with_upper_bound: bool = True,
            stop_with_upper_bound_rtol: float = 1e-3,
            step_size: STEP_SIZES = "frank_wolfe",
        ) -> tuple[HistoryAffineController, ZeroMeanNormalDisturbancesXVW] | \
             tuple[HistoryAffineController, ZeroMeanNormalDisturbancesXVW,
                    tuple[
                        Sequence[LQGZeroMeanController],
                        Sequence[ZeroMeanNormalDisturbancesXVW],
                        list[float], list[float],
                        BestResponseIterations[LQGZeroMeanController,
                                               ZeroMeanNormalDisturbancesXVW]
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
            visualize: `bool` indicating whether to generate a visualization.
            stop_with_upper_bound: `bool` indicating whether to stop when the
                                   upper-bound criterion is satisfied.
            stop_with_upper_bound_rtol: `float` relative tolerance for the
                                        upper-bound stopping criterion.
            step_size: `STEP_SIZES` step-size rule.

        Returns:
            policy: Optimal `HistoryAffineController`.
            disturbances_xvw: Worst-case `ZeroMeanNormalDisturbancesXVW`.
            details: Iteration details, returned when `return_details` is True.

        Note:
            This implementation may be consolidated with the stationary
            Frank-Wolfe implementation in the future.
        """
        # Step size function
        step_size_fct = get_step_size_function(step_size)

        # Details to return if `return_details` is True
        disturbances: list[ZeroMeanNormalDisturbancesXVW] = []
        policies: list[LQGZeroMeanController] = []
        expected_costs: list[float] = []
        upper_bounds: list[float] = []

        # Initial estimate
        if disturbances_xvw_init is None:
            xvw_init = self.xvw_reference
        elif isinstance(disturbances_xvw_init, ZeroMeanNormalDisturbancesXVW):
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
            system_vw = LinearZeroMeanGaussianSystem.copy_with_disturbances(
                self.system, v_t=xvw.v_t, w_t=xvw.w_t,
            )
            lqg = LQGZeroMeanController(system_vw, xvw.x)

            # Compute expected cost
            expected_cost = self.expected_cost(lqg, xvw)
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
            # disturbances covariances (x_cov, v_t_cov, w_t_cov).
            # Note: returns substitute disturbances when maximizer is arbitrary
            xvw_max = self.best_disturbances_responses_to_policy(
                policy=lqg, optimal_substitute_xvw=xvw
            )[0]

            # Upper bound if details are requested
            # Note: matrices computed again, could be optimized (TODO).
            upper_bound = self.expected_cost(lqg, xvw_max)
            if return_details or visualize or stop_with_upper_bound:
                upper_bound = self.expected_cost(lqg, xvw_max)
                upper_bounds.append(upper_bound)

            # Update disturbances covariances
            alpha_k = step_size_fct(k)
            x_cov = xvw.x.cov + alpha_k * (xvw_max.x.cov - xvw.x.cov)
            v_t_cov = xvw.v_t.cov_array() + \
                      alpha_k * (xvw_max.v_t.cov_array() - xvw.v_t.cov_array())
            w_t_cov = xvw.w_t.cov_array() + \
                      alpha_k * (xvw_max.w_t.cov_array() - xvw.w_t.cov_array())

            # Build updated disturbances object (TODO: to be improved.)
            xvw = ZeroMeanNormalDisturbancesXVW(
                x_cov=x_cov,
                v_t_cov=lambda t, v_t_cov=v_t_cov: v_t_cov[t],
                w_t_cov=lambda t, w_t_cov=w_t_cov: w_t_cov[t],
                T=self.T,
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
            bri = BestResponseIterations[LQGZeroMeanController,
                                         ZeroMeanNormalDisturbancesXVW]\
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
        ) -> tuple[HistoryAffineController, ZeroMeanNormalDisturbancesXVW] | \
             tuple[HistoryAffineController, ZeroMeanNormalDisturbancesXVW,
                   tuple[Sequence[ZeroMeanNormalDisturbancesXVW], list[float],
                         list[float]]]:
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
            policy: Optimal `HistoryAffineController`.
            disturbances_xvw: Worst-case `ZeroMeanNormalDisturbancesXVW`.
            details: Iteration details, returned when `return_details` is True.

        Note:
            This is the original Frank-Wolfe implementation retained for
            comparison.
        """
        n, m, p, T = self.dim

        # Step size function
        step_size_fct = get_step_size_function(step_size)

        # Details to return if `return_details` is True
        disturbances: list[ZeroMeanNormalDisturbancesXVW] = []
        expected_costs: list[float] = []
        upper_bounds: list[float] = []

        # Initial estimate
        if disturbances_xvw_init is None:
            xvw_init = self.xvw_reference
        elif isinstance(disturbances_xvw_init, ZeroMeanNormalDisturbancesXVW):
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
            system_vw = LinearZeroMeanGaussianSystem.copy_with_disturbances(
                self.system, v_t=xvw.v_t, w_t=xvw.w_t,
            )
            lqg = LQGZeroMeanController(system_vw, xvw.x)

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
            P_x, P_v, P_w = self.compute_policy_P_diag_matrices(lqg)

            # Maximize the linearized expected cost function for the
            # disturbances covariances (x_cov, v_t_cov, w_t_cov).
            x_cov_max = solve_sdp_optimization_gelbrich_general(
                P=P_x,
                cov_reference=self.x_reference.cov,
                r=self.r_x_bound,
                cov_optimal_substitute=xvw.x.cov,
            )

            v_t_cov_max = np.zeros((self.T, self.n, self.n)) # (T, n, n)
            w_t_cov_max = np.zeros((self.T, self.p, self.p)) # (T, p, p)
            for t in range(T):
                v_t_cov_max[t] = solve_sdp_optimization_gelbrich_general(
                    P=P_v[t],
                    cov_reference=self.v_t_reference(t).cov,
                    r=self.r_v_t_bound(t),
                    cov_optimal_substitute=xvw.v_t(t).cov,
                    )
                w_t_cov_max[t] = solve_sdp_optimization_gelbrich_general(
                    P=P_w[t],
                    cov_reference=self.w_t_reference(t).cov,
                    r=self.r_w_t_bound(t),
                    cov_optimal_substitute=xvw.w_t(t).cov,
                    )

            xvw_max = ZeroMeanNormalDisturbancesXVW(
                x_cov=x_cov_max,
                v_t_cov=lambda t, v_t_cov=v_t_cov_max: v_t_cov[t],
                w_t_cov=lambda t, w_t_cov=w_t_cov_max: w_t_cov[t],
                T=T,
            )

            # Upper bound if details are requested
            if return_details or visualize or stop_with_upper_bound:
                upper_bound = expected_costs[-1] + \
                              np.trace(P_x @ (x_cov_max - xvw.x.cov))
                for t in range(T):
                    upper_bound += \
                        np.trace(P_v[t] @ (v_t_cov_max[t] - xvw.v_t(t).cov)) + \
                        np.trace(P_w[t] @ (w_t_cov_max[t] - xvw.w_t(t).cov))
                upper_bounds.append(upper_bound)

            # Update disturbances covariances
            alpha_k = step_size_fct(k)
            x_cov = xvw.x.cov + alpha_k * (xvw_max.x.cov - xvw.x.cov)
            v_t_cov = xvw.v_t.cov_array() + \
                      alpha_k * (xvw_max.v_t.cov_array() - xvw.v_t.cov_array())
            w_t_cov = xvw.w_t.cov_array() + \
                      alpha_k * (xvw_max.w_t.cov_array() - xvw.w_t.cov_array())

            # Build updated disturbances object
            xvw = ZeroMeanNormalDisturbancesXVW(
                x_cov=x_cov,
                v_t_cov=lambda t: v_t_cov[t],
                w_t_cov=lambda t: w_t_cov[t],
                T=T,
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
        if not all(
            isinstance(d, ZeroMeanNormalDisturbancesXVW)
            for d in disturbances
        ):
            raise TypeError(
                "The disturbances must be a sequence of "
                "`ZeroMeanNormalDisturbancesXVW` instances."
            )
        disturbances = cast(Sequence[ZeroMeanNormalDisturbancesXVW],
                            disturbances)

        # Initial state x
        xs = [d.x for d in disturbances]

        subplot_graph_x, subplot_evolution_x = \
            vis.disturbance_evolution_plotly_plots(
                xs, self.x_reference, self.r_x_bound,
                "x",
                r"\mathrm{x}",
                r"$\text{Initial state } \mathrm{x}$",
                vis.COLOR_INITIAL_STATE,
            )

        # Process disturbances v_t and measurement disturbances w_t
        subplot_graph_vs, subplot_graph_ws = [], []

        # Add ellipsis if too many time steps
        max_num_timesteps_displayed = 10
        T = self.T
        t_indices = range(T)
        if T > max_num_timesteps_displayed:
            t_indices = np.append(np.arange(max_num_timesteps_displayed-1), T)
        ellipsis = {
            "title": "",
            "traces": go.Table(
                header=dict(values=[""], fill_color="white",
                            line_color="white"),
                cells=dict(
                    values=[[r"$\vdots$"]],
                    align="center",
                    font=dict(size=32),
                    fill_color="white",
                    line_color="white"
                )
            )
        }
        for t in t_indices:
            if t is None:
                subplot_graph_vs.append(ellipsis)
                subplot_graph_ws.append(ellipsis)
                continue

            vs = [d.v_t(t) for d in disturbances]
            ws = [d.w_t(t) for d in disturbances]

            # Process disturbance v
            subplot_graph_v, subplot_evolution_v = \
                vis.disturbance_evolution_plotly_plots(
                    vs, self.v_t_reference(t), self.r_v_t_bound(t),
                    f"v{t}",
                    "v_{" + f"{t}" + "}",
                    r"$\text{Process disturbance } v_{" + f"{t}" + \
                    r"} \text{ at time } t =" + f"{t}" + r"$",
                    vis.COLOR_PROCESS,
                )
            subplot_graph_v["shared_x_axis_identifier"] = "process"
            subplot_graph_vs.append(subplot_graph_v)

            # Measurement disturbance w
            subplot_graph_w, subplot_evolution_w = \
                vis.disturbance_evolution_plotly_plots(
                    ws, self.w_t_reference(t), self.r_w_t_bound(t),
                    f"w{t}",
                    "w_{" + f"{t}" + "}",
                    r"$\text{Measurement disturbance } w_{" + f"{t}" + \
                    r"} \text{ at time } t =" + f"{t}" + r"$",
                    vis.COLOR_MEASUREMENT,
                )
            subplot_graph_w["shared_x_axis_identifier"] = "measurement"
            subplot_graph_ws.append(subplot_graph_w)

        # Expected cost
        subplot_cost, subplot_convergence_gap = vis.cost_evolution_plotly_plot(
            expected_costs, upper_bounds=upper_bounds, return_gap_plot=True,
        )

        # Game description table
        game_description = vis.game_description_plotly_table(
            self, t_indices=list(t_indices)
        )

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
            r"$\quad" + optimal_policy.latex(decimals=2, max_dim=10)[1:]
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
                subplot_graph_x,
                None
            ],
        ] + \
        [[v, w] for v, w in zip(subplot_graph_vs, subplot_graph_ws)] + \
        [
            [
                subplot_cost,
                {
                    "title": r"$\text{System and parameters}$",
                    "traces": game_description,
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

        logger.info(
            f"Successfully saved the Frank-Wolfe plot `{title}` to "
            f"`{output_html}`."
        )

    def solve_min_max(self) -> \
        tuple[HistoryAffineController, ZeroMeanNormalDisturbancesXVW]:
        """
        Solve the min-max problem for the game.

        Returns:
            policy: `HistoryAffineController` the optimal linear policy without
                    affine terms (i.e., `q=0`) that minimizes the expected cost
                    against the worst-case disturbances.
            disturbances_xvw: `ZeroMeanNormalDisturbancesXVW` the worst-case
                              zero-mean Gaussian disturbances that maximize the
                              expected cost against the optimal policy. Note
                              that these disturbances are not necessarily
                              unique.
        """
        # Solve max-min problem via Frank-Wolfe algorithm
        policy, disturbances_xvw = \
            self.solve_max_min_via_frank_wolfe(visualize=False)

        # Verify positive definiteness of the measurement noise covariances
        eigvals = np.linalg.eigvalsh(disturbances_xvw.w_t.cov_array())
        if not eigvals.min() > 1e-8:
            raise ValueError(
                "The optimal measurement noise covariance matrices must be "
                "positive definite. If not, the inner policy minimizer "
                "is not unique and the max-min solution can't be used as "
                "a min-max solution."
            )

        # Return min-max solution
        return policy, disturbances_xvw
