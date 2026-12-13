# Typing
from typing import Optional, cast, Sequence, Literal

# NumPy
import numpy as np
from numpy.typing import NDArray

# Python
from pathlib import Path

# Plotly
import plotly.graph_objects as go

# DR-LQG
from drlqg.systems import LinearSystem
from drlqg.controllers import Controller
from drlqg.distributions import Distribution
from drlqg.disturbances import StationaryDisturbance, StationaryDisturbancesXVW
from drlqg.game.game import DRGame, DisturbancesXVW
from drlqg import visualization as vis
from drlqg.utils import OUT_FOLDER

# Utils
from alutils import get_logger
from alutils.plotly import build_plotly_plot
logger = get_logger(__name__)


class DRStationaryGame(DRGame):
    r"""
    Special case of `DRGame` in which the reference distributions and the
    admissible disturbances are stationary.

    Assumptions:
        1. The initial-state, process, and measurement reference distributions
           are stationary.
        2. The Devil is restricted to stationary initial-state, process, and
           measurement disturbance laws.
        3. The process and measurement Wasserstein radii are constant over
           time.
    """

    def __init__(
            self,
            system: LinearSystem,
            *,
            x_reference: Optional[Distribution] = None,
            v_reference: Optional[Distribution] = None,
            w_reference: Optional[Distribution] = None,
            xvw_reference: Optional[StationaryDisturbancesXVW] = None,
            r_x_bound: float,
            r_v_bound: float,
            r_w_bound: float,
        ) -> None:
        """
        Initializes the stationary game.

        Args:
            system: `LinearSystem` to control.
            r_x_bound: `float` Wasserstein radius of the initial state.
            r_v_bound: `float` Wasserstein radius of the process disturbance.
            r_w_bound: `float` Wasserstein radius of the measurement
                       disturbance.

        Partially Required Args:
            x_reference: `Distribution` reference distribution of the initial
                         state.
            v_reference: `Distribution` reference distribution of the process
                         disturbance.
            w_reference: `Distribution` reference distribution of the
                         measurement disturbance.
            xvw_reference: `StationaryDisturbancesXVW` containing the three
                           reference distributions.

        Note:
            1. The process and measurement distributions of the `system` are
               irrelevant.
            2. The current and initial states of the `system` are irrelevant.
        """

        # Reference distributions
        if xvw_reference is not None and \
           any([x_reference is not None, v_reference is not None,
                w_reference is not None]):
            raise ValueError(
                "Either `xvw_reference` or the individual `x_reference`, "
                "`v_reference`, `w_reference` arguments, must be "
                "provided, but not both."
            )

        if xvw_reference is None:
            if x_reference is None:
                raise ValueError(
                    "If `xvw_reference` is not provided, the reference "
                    "distribution of the state `x_reference` must be "
                    "provided."
                )
            if v_reference is None:
                raise ValueError(
                    "If `xvw_reference` is not provided, the reference "
                    "distribution of the process disturbance `v_reference` "
                    "must be provided."
                )
            if w_reference is None:
                raise ValueError(
                    "If `xvw_reference` is not provided, the reference "
                    "distribution of the measurement disturbance "
                    "`w_reference` must be provided."
                )
            xvw_reference = StationaryDisturbancesXVW(
                x=x_reference,
                v=v_reference,
                w=w_reference,
                T=system.T
            )
        else:
            if not isinstance(xvw_reference, StationaryDisturbancesXVW):
                raise TypeError(
                    "The `xvw_reference` must be a `StationaryDisturbancesXVW` "
                    "instance."
                )

        super().__init__(
            system=system,
            xvw_reference=xvw_reference,
            r_x_bound=r_x_bound,
            r_v_t_bound=lambda t: r_v_bound,
            r_w_t_bound=lambda t: r_w_bound,
        )

    @property
    def xvw_reference(self) -> StationaryDisturbancesXVW:
        """
        `StationaryDisturbancesXVW`: the stationary reference disturbances of
        the game.
        """
        return cast(StationaryDisturbancesXVW, super().xvw_reference)

    @property
    def v_t_reference(self) -> StationaryDisturbance:
        """
        `StationaryDisturbance`: the stationary reference distribution of the
        process disturbance `v`.
        """
        return self.xvw_reference.v_t

    @property
    def w_t_reference(self) -> StationaryDisturbance:
        """
        `StationaryDisturbance`: the stationary reference distribution of the
        measurement disturbance `w`.
        """
        return self.xvw_reference.w_t

    @property
    def v_reference(self) -> Distribution:
        """
        `Distribution`: the reference distribution of the process disturbance.
        """
        return self.v_t_reference.p

    @property
    def w_reference(self) -> Distribution:
        """
        `Distribution`: the reference distribution of the measurement
        disturbance.
        """
        return self.w_t_reference.p

    @property
    def r_v_bound(self) -> float:
        """
        `float`: the Wasserstein radius of the process disturbance.
        """
        return self.r_v_t_bound(0)

    @property
    def r_w_bound(self) -> float:
        """
        `float`: the Wasserstein radius of the measurement disturbance.
        """
        return self.r_w_t_bound(0)

    def check_disturbances_assumptions(
            self,
            disturbances_xvw: DisturbancesXVW
        ) -> StationaryDisturbancesXVW:
        """
        Verify that the disturbances are stationary distributions.

        Args:
            disturbances_xvw: `DisturbancesXVW` to verify.

        Returns:
            disturbances_xvw: The verified `StationaryDisturbancesXVW`
                              instance.
        """
        super().check_disturbances_assumptions(disturbances_xvw)
        if not isinstance(disturbances_xvw, StationaryDisturbancesXVW):
            raise ValueError(
                "The disturbances are assumed to be stationary. They must "
                "therefore be provided as a `StationaryDisturbancesXVW` "
                "instance."
            )
        return disturbances_xvw

    def best_disturbances_responses_to_policy(
            self, policy: Controller
        ) -> Sequence[StationaryDisturbancesXVW]:
        """
        Computes the best stationary disturbances responses to a policy.

        Args:
            policy: `Controller` for which to compute the best responses.

        Returns:
            disturbances_xvw: `Sequence[StationaryDisturbancesXVW]` containing
                              the best responses.
        """
        raise NotImplementedError(
            "Best disturbances response to policy is not implemented for "
            f"DRGame of type `{self.__class__.__name__}`."
        )

    def in_ambiguity_set(
            self,
            disturbances_xvw: DisturbancesXVW,
            rtol: float = 1e-6, atol: float = 1e-5
        ) -> bool:
        """
        Checks if the provided disturbances (x, v, w) belong to the Wasserstein
        ambiguity set.

        Args:
            disturbances_xvw: `DisturbancesXVW` to check.

        Optional Args:
            rtol: `float` relative comparison tolerance.
            atol: `float` absolute comparison tolerance.

        Returns:
            in_ambiguity_set: `bool` indicating whether the disturbances belong
                              to the ambiguity set.
        """
        x, v, w = DRStationaryGame.check_disturbances_assumptions(
            self, disturbances_xvw
        )

        r_x = Distribution.wasserstein_distance(x, self.x_reference)
        r_v = Distribution.wasserstein_distance(v, self.v_reference)
        r_w = Distribution.wasserstein_distance(w, self.w_reference)
        return r_x <= self.r_x_bound * (1 + rtol) + atol and \
               r_v <= self.r_v_bound * (1 + rtol) + atol and \
               r_w <= self.r_w_bound * (1 + rtol) + atol

    def solve_min_max(self) -> tuple[Controller, StationaryDisturbancesXVW]:
        """
        Solves the min-max problem of the DRGame.

        Returns:
            policy: `Controller` optimal policy that minimizes the expected
                    cost against the worst-case disturbances.
            disturbances_xvw: `StationaryDisturbancesXVW` worst-case
                              disturbances that maximize the expected cost
                              against the optimal policy. Note that these
                              disturbances are not necessarily unique.
        """
        raise NotImplementedError(
            "Min-max solver is not implemented for DRGame of type "
            f"{self.__class__.__name__}."
        )

    def as_nonstationary_game(
            self,
        ) -> DRGame:
        """
        Convert the game to a nonstationary `DRGame`.

        Returns:
            game: Equivalent nonstationary `DRGame`.
        """
        # Note: self.r_v_t_bound = lambda t: self.r_v_bound
        return DRGame(
            system=self.system,
            xvw_reference=self.xvw_reference,
            r_x_bound=self.r_x_bound,
            r_v_t_bound=self.r_v_t_bound,
            r_w_t_bound=self.r_w_t_bound,
        )

    def stationary_vs_nonstationary_analysis(
            self,
            *,
            title: str = "Stationary vs. Nonstationary Disturbances",
            output_html: Path | str = \
                OUT_FOLDER / "stationary_vs_non_stationary.html",
        ) -> None:
        """
        Compares the stationary and nonstationary games and visualizes the
        resulting policies, disturbances, and costs.

        Optional Args:
            title: `str` title of the comparison plot.
            output_html: `Path` or `str` output path for the HTML plot.

        Note:
             The analysis solves both games and evaluates each optimal policy
            against disturbances from the other ambiguity model.
        """
        # Stationary and nonstationary games
        stationary_game = self
        nonstationary_game = self.as_nonstationary_game()

        # Solve for the Nash equilibria
        stationary_policy, stationary_disturbances = \
            stationary_game.solve_min_max()

        nonstationary_policy, nonstationary_disturbances = \
            nonstationary_game.solve_min_max()

        # Compute the expected cost when using the nonstationary policy
        # `nonstationary_policy` applied for its corresponding worst-case
        # stationary disturbances

        # Compute the best stationary disturbances response to the
        # nonstationary policy `nonstationary_policy`
        stationary_response_to_nonstationary_policy = \
            stationary_game.best_disturbances_responses_to_policy(
                nonstationary_policy,
            )[0]

        stationary_response_to_nonstationary_policy_cost = \
            stationary_game.expected_cost(
                nonstationary_policy,
                stationary_response_to_nonstationary_policy
            )

        # Compute the best nonstationary disturbances response to the
        # stationary policy `stationary_policy`
        nonstationary_response_to_stationary_policy = \
            nonstationary_game.best_disturbances_responses_to_policy(
                nonstationary_policy,
            )[0]

        nonstationary_response_to_stationary_policy_cost = \
            nonstationary_game.expected_cost(
                stationary_policy,
                nonstationary_response_to_stationary_policy
            )

        # Game description table
        stationary_game_description = \
            vis.game_description_plotly_table(stationary_game)

        nonstationary_game_description = \
            vis.game_description_plotly_table(nonstationary_game)

        def build_table(
                game: DRGame,
                policy: Controller,
                disturbances: DisturbancesXVW,
            ) -> go.Table:

            cost = game.expected_cost(policy, disturbances)

            is_nash, J_low, J_high = game.is_nash(
                    policy, disturbances, return_payoffs=True
            )

            values = [
                # Cost
                r"$\text{Min-max expected cost } \overline{J}: " + \
                r"\quad " + f"{cost:.2f}$",
                # Policy
                r"$\text{Security policy } \overline{\pi}: " + \
                r"\\ \quad" + \
                policy.latex(decimals=2, max_dim=10)[1:],
                # Disturbances
                r"$\text{Worst-case disturbances } \tilde{\mathbb P}:$",
                *disturbances.latex_list(max_dim=10, num_quad_space=1),
                # Nash equilibrium
                r"$\text{The pair } (\overline{\pi}, \tilde{\mathbb P}) " + \
                r"\text{ " + \
                ("appears " if is_nash else "does NOT appear ") + \
                r"to be a Nash equilibrium.} " + \
                r"\\ \quad " + \
                r"\text{- the best policy response cost to the disturbances }" + \
                r"\tilde{\mathbb P} \text{ is } " + \
                r"\textrm{min}_{\pi} J(\pi, \tilde{\mathbb P}) = " + \
                f"{J_low:.2f} " + \
                r"\\ \quad " + \
                r"\text{- the best disturbances response cost to the policy }" + \
                r"\overline{\pi} \text{ is } " + \
                r"\textrm{max}_{\mathbb P} J(\overline{\pi}, \mathbb P) = " + \
                f"{J_high:.2f}$",
            ]

            return go.Table(
                header=dict(values=[""], fill_color="white", line_color="white"),
                cells=dict(
                    values=[values],
                    align="left",
                    font=dict(size=16),
                    fill_color="white",
                    line_color="white"
                )
            )

        # Results
        stationary_results = build_table(
            game=stationary_game,
            policy=stationary_policy,
            disturbances=stationary_disturbances,
        )
        nonstationary_results = build_table(
            game=nonstationary_game,
            policy=nonstationary_policy,
            disturbances=nonstationary_disturbances,
        )


        def build_response_table(
                policy: Controller,
                disturbances_response: DisturbancesXVW,
                cost: float,
                base: Literal["stationary", "nonstationary"],
            ) -> go.Table:

            opposite = "nonstationary" if base == "stationary" else "stationary"
            policy_latex = r"\pi_\text{" + base + "}"
            disturbances_latex = r"\tilde{\mathbb P}_\text{" + opposite + "}"
            values = [
                r"$\text{Consider the above policy }" + policy_latex +
                r"\text{ that is optimal when dealing with " + base +
                " disturbances.}" + r"\\ \quad " +
                policy.latex(decimals=2, max_dim=10)[1:],
                r"$\text{Let } " + disturbances_latex + \
                r" \text{ be the worst-case " + opposite + " disturbances } " +
                r"\text{ as a reponse to }" + policy_latex + r" \text{.}$",
                r"$\text{Associated worst-case expected cost }: \quad J(" +
                policy_latex + ", " + disturbances_latex + "):"
                f"{cost:.2f}$",
                r"$\text{The worst-case " + opposite + " disturbances are } " +
                disturbances_latex + r":$",
                *disturbances_response.latex_list(max_dim=10, num_quad_space=1),
            ]

            return go.Table(
                header=dict(values=[""], fill_color="white", line_color="white"),
                cells=dict(
                    values=[values],
                    align="left",
                    font=dict(size=16),
                    fill_color="white",
                    line_color="white"
                )
            )

        # Mixed results
        nonstationary_response_to_stationary_policy_results = \
            build_response_table(
                policy=stationary_policy,
                disturbances_response= \
                    nonstationary_response_to_stationary_policy,
                cost=nonstationary_response_to_stationary_policy_cost,
                base="stationary",
            )

        stationary_response_to_nonstationary_policy_results = \
            build_response_table(
                policy=nonstationary_policy,
                disturbances_response= \
                    stationary_response_to_nonstationary_policy,
                cost=stationary_response_to_nonstationary_policy_cost,
                base="nonstationary",
            )

        # Plot layout
        plot = [
            [
                {
                    "title": r"$\text{Stationary disturbances}$",
                    "traces": stationary_results,
                    "colspan": 1,
                    "rowspan": 2,
                },
                {
                    "title": r"$\text{Nonstationary disturbances}$",
                    "traces": nonstationary_results,
                    "colspan": 1,
                    "rowspan": 2,
                }
            ],
            [
                None,
                None
            ],
            [
                {
                    "title":
                        r"$\text{Stationary policy for nonstationary "
                        r"disturbances}$",
                    "traces": nonstationary_response_to_stationary_policy_results,
                    "rowspan": 2,
                },
                {
                    "title":
                        r"$\text{Nonstationary policy for stationary "
                        r"disturbances}$",
                    "traces": stationary_response_to_nonstationary_policy_results,
                    "rowspan": 2,
                }
            ],
            [
                None,
                None
            ],
            [
                {
                    "title": r"$\text{Stationary game parameters}$",
                    "traces": stationary_game_description,
                    "rowspan": 2,
                },
                {
                    "title": r"$\text{Nonstationary game parameters}$",
                    "traces": nonstationary_game_description,
                    "rowspan": 2,
                }
            ],
            [
                None,
                None,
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
            f"Successfully saved the Frank-Wolfe plot `{title}` to "
            f"`{output_html}`."
        )
