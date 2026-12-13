# Typing
from typing import Optional, Callable, Sequence, overload, Literal

# NumPy
import numpy as np

# Python
from pathlib import Path

# DR-LQG
from drlqg import Timestep
from drlqg.systems import LinearSystem, LinearSystemCopyWithDisturbances
from drlqg.controllers import Controller, HistoryAffineController
from drlqg.distributions import Distribution
from drlqg.disturbances import DisturbancesXVW, Disturbance
from drlqg.minmax import ZeroSumGame, BestResponseIterations
from drlqg.utils import time_bounded, OUT_FOLDER

# Utils
from alutils import get_logger
logger = get_logger(__name__)

class DRGame:
    r"""
    LQG distributional robust optimization problem that can be interpreted as a
    two-player zero-sum game between a control engineer and the Devil.

    The control engineer aims to minimize the expected cost of a linear system
    by picking a control law, while the Devil aims to maximize the expected cost
    by picking the process and measurement disturbance laws.

    Assumptions:
        1. The system is a `LinearSystem`.
        2. The system is finite horizon.
        3. The control input cost matrices `R_t` are positive definite (>0).
    """

    def __init__(
            self,
            system: LinearSystem,
            *,
            x_reference: Optional[Distribution] = None,
            v_t_reference: Optional[Disturbance] = None,
            w_t_reference: Optional[Disturbance] = None,
            xvw_reference: Optional[DisturbancesXVW] = None,
            r_x_bound: float,
            r_v_t_bound: Callable[[Timestep], float],
            r_w_t_bound: Callable[[Timestep], float],
        ) -> None:
        """
        Initializes the DRGame.

        Note:
            The process and measurement distributions of the `system` are
            irrelevant.
        Note:
            The current state or initial state of the system is irrelevant.
        """
        # System assumptions
        if not isinstance(system, LinearSystem) or not system.is_finite_horizon:
            raise ValueError(
                "The system must be a finite-horizon `LinearSystem`."
            )
        if not np.all(np.linalg.det(system.R_t_array()) > 0):
            raise ValueError(
                "The system cost matrices `R_t` must all be positive definite."
            )
        self.__system = system

        # Reference distributions
        if xvw_reference is not None and \
            any([x_reference is not None, v_t_reference is not None,
                 w_t_reference is not None]):
            raise ValueError(
                "Either `xvw_reference` or the individual `x_reference`, "
                "`v_t_reference`, `w_t_reference` arguments, must be " +
                "provided, but not both."
            )

        if xvw_reference is None:
            if x_reference is None:
                raise ValueError(
                    "If `xvw_reference` is not provided, the reference " +
                    "distribution of the state `x_reference` must be provided.")
            if v_t_reference is None:
                raise ValueError(
                    "If `xvw_reference` is not provided, the reference " +
                    "distribution of the process disturbance `v_t_reference` " +
                    "must be provided.")
            if w_t_reference is None:
                raise ValueError(
                    "If `xvw_reference` is not provided, the reference " +
                    "distribution of the measurement disturbance " +
                    "`w_t_reference` must be provided.")
            self.__xvw_reference = DisturbancesXVW(
                x=x_reference,
                v_t=v_t_reference,
                w_t=w_t_reference,
                T=system.T
            )
        else:
            if not isinstance(xvw_reference, DisturbancesXVW):
                raise TypeError(
                    "The `xvw_reference` must be a `DisturbancesXVW` instance."
                )
            if not xvw_reference.T == system.T:
                raise ValueError(
                    "The time horizon `T` of the reference disturbances " +
                    "`xvw_reference` must match the system time horizon `T`."
                )
            self.__xvw_reference = xvw_reference

        # Verify dimensions of the reference distributions
        system.verify_disturbances_dimensions(self.xvw_reference)

        # Verify Wasserstein radii
        if not isinstance(r_x_bound, (int, float)) or r_x_bound < 0:
            raise ValueError(
                "The Wasserstein radius of the state reference distribution " +
                "`r_x_bound` must be a non-negative scalar (>=0)."
            )
        if not callable(r_v_t_bound) or \
           not all(isinstance(r_v_t_bound(t), (int, float)) and \
                   r_v_t_bound(t) >= 0 for t in range(self.T)):
            raise ValueError(
                "The Wasserstein radii of the process disturbances " +
                "`r_v_t_bound` must be a callable that returns non-negative " +
                "scalars (>=0) for all time steps `t`."
            )
        if not callable(r_w_t_bound) or \
           not all(isinstance(r_w_t_bound(t), (int, float)) and \
                   r_w_t_bound(t) >= 0 for t in range(self.T)):
            raise ValueError(
                "The Wasserstein radii of the measurement disturbances " +
                "`r_w_t_bound` must be a callable that returns non-negative " +
                "scalars (>=0) for all time steps `t`."
            )

        # Wasserstein radii
        self.__r_x_bound = r_x_bound
        self.__r_v_t_bound = r_v_t_bound
        self.__r_w_t_bound = r_w_t_bound

    # Properties
    @property
    def system(self) -> LinearSystem:
        """
        `LinearSystem`: the controlled system of the game.
        """
        return self.__system

    @property
    def n(self) -> int:
        """
        `int`: the dimension of the state.
        """
        return self.system.n

    @property
    def m(self) -> int:
        """
        `int`: the dimension of the control input.
        """
        return self.system.m

    @property
    def p(self) -> int:
        """
        `int`: the dimension of the measurement.
        """
        return self.system.p

    @property
    def T(self) -> int:
        """
        `int`: the time horizon of the game.
        """
        return self.system.T

    @property
    def dim(self) -> tuple[int, int, int, int]:
        """
        `tuple[int, int, int, int]`: the dimensions of the state, control input,
        measurement and time horizon of the game, i.e. `(n, m, p, T)`.
        """
        return self.system.dim

    @property
    def xvw_reference(self) -> DisturbancesXVW:
        """
        `DisturbancesXVW`: the reference disturbances of the game.
        """
        return self.__xvw_reference

    @property
    def x_reference(self) -> Distribution:
        """
        `Distribution`: the reference distribution of the state.
        """
        return self.__xvw_reference.x

    @property
    def v_t_reference(self) -> Disturbance:
        """
        `Disturbance`: the reference distribution of the process disturbance
        `v_t`.
        """
        return self.__xvw_reference.v_t

    @property
    def w_t_reference(self) -> Disturbance:
        """
        `Disturbance`: the reference distribution of the measurement
        disturbance `w_t`.
        """
        return self.__xvw_reference.w_t

    @property
    def r_x_bound(self) -> float:
        """
        `float`: the Wasserstein radius of the state reference distribution.
        """
        return self.__r_x_bound

    @time_bounded("T-1")
    def r_v_t_bound(self, t: Timestep) -> float:
        """
        `float`: the Wasserstein radius of the process disturbance at time
        step `t`.
        """
        return self.__r_v_t_bound(t)

    @time_bounded("T-1")
    def r_w_t_bound(self, t: Timestep) -> float:
        """
        `float`: the Wasserstein radius of the measurement disturbance at time
        step `t`.
        """
        return self.__r_w_t_bound(t)

    def check_disturbances_assumptions(
            self,
            disturbances_xvw: DisturbancesXVW
        ) -> DisturbancesXVW:
        """
        Verify that the disturbances dimensions match the system dimensions.
        """
        self.system.verify_disturbances_dimensions(disturbances_xvw)
        return disturbances_xvw

    def check_policy_assumptions(
            self,
            policy: Controller
        ) -> Controller:
        """ No assumptions made on the policy. """
        return policy

    def in_ambiguity_set(
            self,
            disturbances_xvw: DisturbancesXVW,
            rtol: float = 1e-6, atol: float = 1e-5
        ) -> bool:
        """
        Checks if the provided disturbances (v, w) belong to the Wasserstein
        ambiguity set.
        """
        # Verify disturbances assumptions
        self.check_disturbances_assumptions(disturbances_xvw)

        # Unpack disturbances
        x, v_t, w_t = disturbances_xvw.unpack()

        # Initial state disturbance
        r_x = Distribution.wasserstein_distance(x, self.x_reference)
        if r_x > self.r_x_bound * (1 + rtol) + atol:
            return False

        # Process disturbances
        for t in range(self.T):
            r_v = Distribution.wasserstein_distance(v_t(t),
                                                    self.v_t_reference(t))
            if r_v > self.r_v_t_bound(t) * (1 + rtol) + atol:
                return False

        # Measurement disturbances
        for t in range(self.T):
            r_w = Distribution.wasserstein_distance(w_t(t),
                                                    self.w_t_reference(t))
            if r_w > self.r_w_t_bound(t) * (1 + rtol) + atol:
                return False

        return True

    def expected_cost(
            self,
            policy: Controller,
            disturbances_xvw: DisturbancesXVW,
        ) -> float:

        # Verify disturbances assumptions
        self.check_disturbances_assumptions(disturbances_xvw)

        # Verify policy assumptions
        self.check_policy_assumptions(policy)

        # Unpack disturbances
        x, v_t, w_t = disturbances_xvw.unpack()

        # Copy system with new disturbances
        # Note: the output system type will automatically be determined based on
        #       the input system and disturbances types. This is useful for
        #       optimizing the expected cost computation.
        system_v_w = LinearSystemCopyWithDisturbances(self.system, v_t, w_t)

        if not isinstance(policy, HistoryAffineController):
            raise NotImplementedError(
                f"Expected cost computation is not yet supported for " + \
                f"controllers of type `{policy.__class__.__name__}`."
            )

        # Use `HistoryAffineController` analytical cost expression for
        # `LinearSystem`.
        cost = HistoryAffineController.analytical_expected_cost(
            policy, system_v_w, x
        )
        return cost

    def best_policy_responses_to_disturbances(
            self, disturbances_xvw: DisturbancesXVW
        ) -> Sequence[Controller]:
        raise NotImplementedError(
            f"Best policy response to disturbances is not implemented for " +
            f"the DRGame of type `{self.__class__.__name__}`."
        )

    def best_disturbances_responses_to_policy(
            self, policy: Controller
        ) -> Sequence[DisturbancesXVW]:
        raise NotImplementedError(
            f"Best disturbances response to policy is not implemented for " + \
            f"DRGame of type `{self.__class__.__name__}`."
        )

    def policy_distance(
            self,
            policy_1: Controller,
            policy_2: Controller
        ) -> float:
        raise NotImplementedError(
            f"Policy distance is not implemented for DRGame of type " + \
            f"{self.__class__,__name__}."
        )

    def disturbance_distance(
            self,
            disturbances_xvw_1: DisturbancesXVW,
            disturbances_xvw_2: DisturbancesXVW,
        ) -> float:
        raise NotImplementedError(
            f"Disturbance distance is not implemented for DRGame of type " + \
            f"{self.__class__,__name__}."
        )

    def zero_sum_game(self) -> ZeroSumGame[Controller, DisturbancesXVW]:
        """
        Converts the DRGame to a zero-sum game.

        Returns:
            zero_sum_game: the `ZeroSumGame` game representation of the DRGame.
        """
        return ZeroSumGame(
            payoff=self.expected_cost,
            best_response_x=self.best_policy_responses_to_disturbances,
            best_response_y=self.best_disturbances_responses_to_policy,
        )

    def solve_iterated_best_response(
            self,
            title: str = "Iterated best response",
            output_html: Path | str = \
                OUT_FOLDER / "iterated_best_response.html",
            disturbances_xvw_init: Optional[DisturbancesXVW] = None,
            policy_init: Optional[Controller] = None,
            max_num_iterations: int = 25,
            visualize: bool = True,
        ) -> BestResponseIterations:
        """
        Runs the iterated best response algorithm to solve the zero-sum game.

        Optional Args:
            title: `str` the title of the plot.
            output_html: `Path` or `str` the path to save the plot.
            max_num_iterations: `int` the maximum number of iterations for the
                                best response algorithm. Default is `25`.
            disturbances_xvw_init: `DisturbancesXVW` the initial disturbances.
            policy_init: `Controller` the initial policy.

        Note:
            If both `disturbances_xvw_init` and `policy_init` are `None`, the
            reference disturbances will be used as the initial disturbances.
        """
        # Build associated zero-sum game
        zero_sum_game = self.zero_sum_game()

        # Handle initial disturbances or policy
        if disturbances_xvw_init is not None and policy_init is not None:
            raise ValueError(
                "Either `disturbances_xvw_init` or `policy_init` must be " +
                "provided, not both. Note that both can be `None` " +
                "to use the reference disturbances as initialiaztion."
            )

        # Initial disturbances to ndarray if needed
        if disturbances_xvw_init is not None:
            self.check_disturbances_assumptions(disturbances_xvw_init)
            if not self.in_ambiguity_set(disturbances_xvw_init):
                raise ValueError(
                    "The initial disturbances must belong to the ambiguity set."
                )

        if disturbances_xvw_init is None and policy_init is None:
            disturbances_xvw_init = self.xvw_reference

        # Note: either `policy_init` or `disturabnces_xvw_init` is `None`.
        policy_star, distrubances_xvw_star, details = \
            zero_sum_game.solve_iterated_best_response(
                x_init=policy_init,
                y_init=disturbances_xvw_init,
                distance_x=self.policy_distance,
                eps_x=1e-8,
                distance_y=self.disturbance_distance,
                eps_y=1e-8,
                return_details=True,
                max_num_iterations=max_num_iterations,
            )

        if visualize:
            self._visualize_iterated_best_response(details, title, output_html)
        return details

    def _visualize_iterated_best_response(
            self,
            details: BestResponseIterations[Controller, DisturbancesXVW],
            title: str,
            output_html: Path | str
        ) -> None:
        raise NotImplementedError(
            f"Iterated best response visualization is not implemented for " +
            f"DRGame of type {self.__class__.__name__}."
        )

    @overload
    def is_nash(
            self,
            policy: Controller,
            disturbances_xvw: DisturbancesXVW,
            *,
            return_payoffs: Literal[False] = False
        ) -> bool: ...

    @overload
    def is_nash(
            self,
            policy: Controller,
            disturbances_xvw: DisturbancesXVW,
            *,
            return_payoffs: Literal[True]
        ) -> tuple[bool, float, float]: ...

    def is_nash(
            self,
            policy: Controller,
            disturbances_xvw: DisturbancesXVW,
            *,
            return_payoffs: bool = False
        ) -> bool | tuple[bool, float, float]:
        """
        Checks if the provided policy and disturbances form a Nash equilibrium.

        Args:
            policy: `Controller` the policy to check.
            disturbances_xvw: `DisturbancesXVW` the disturbances to check.

        Optional Args:
            return_payoffs: `bool` if True, returns the best-response payoffs.
                             Default is False.

        Returns:
            `bool`: True if the policy and disturbances pair forms a Nash
                    equilibrium, False otherwise.

        Optional Returns:
            best_policy_response_to_disturbances_cost: `float` the best response
                cost of the policy against the given disturbances.
            best_disturbances_response_to_policy_cost: `float` the best response
                cost of the disturbances against the given policy.
        """
        # Check disturbances assumptions
        disturbances_xvw = self.check_disturbances_assumptions(disturbances_xvw)

        # Check policy assumptions
        policy = self.check_policy_assumptions(policy)

        # Check if the disturbances are in the ambiguity set
        if not self.in_ambiguity_set(disturbances_xvw):
            raise ValueError(
                "The disturbances do not belong to the ambiguity set. " +
                "Therefore, the disturbances cannot form a Nash equilibrium."
            )

        zero_sum_game = self.zero_sum_game()

        return zero_sum_game.is_nash(
            x=policy,
            y=disturbances_xvw,
            return_payoffs=return_payoffs,
            rtol=5e-2, atol=5e-2,
        )

    def solve_min_max(self) -> tuple[Controller, DisturbancesXVW]:
        """
        Solves the min-max problem of the DRGame.

        Returns:
            policy: `Controller` the optimal policy that minimizes the expected
                    cost against the worst-case disturbances.
            disturbances_xvw: `DisturbancesXVW` the worst-case disturbances that
                               maximize the expected cost against the optimal
                               policy. Note that these disturbances are not
                               necessarily unique.
        """
        raise NotImplementedError(
            f"Min-max solver is not implemented for DRGame of type " + \
            f"{self.__class__.__name__}."
        )
