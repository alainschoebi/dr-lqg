# Python
from pathlib import Path

# DR-LQG
from drlqg.distributions import Normal
from drlqg.systems import LinearSystemCopyWithDisturbances
from drlqg.disturbances import StationaryZeroMeanNormalDisturbancesXVW
from drlqg.game import DRLinearStationaryZeroMeanGaussianGame
from drlqg.utils import OUT_FOLDER
from drlqg.controllers import LQGZeroMeanController
import drlqg.visualization as vis

# DR-LQG Pendulum
from drlqg.examples.pendulum.config import CONFIG_PENDULUM
from drlqg.examples.pendulum.inverted_pendulum import InvertedPendulum
from drlqg.examples.pendulum.linearized_inverted_pendulum import \
    LinearizedInvertedPendulum
from drlqg.examples.pendulum.robust.scenario_plot import plot_scenario

# Utils
from alutils import get_logger
from alutils.plotly import build_plotly_plot
logger = get_logger(__name__)

# Logging
import logging
logging.basicConfig(level=logging.INFO)

def run_pendulum_scenario(
        *,
        physical_pendulum: InvertedPendulum = InvertedPendulum.from_yaml(
            CONFIG_PENDULUM / "v_high_w_low.yaml"
        ),
        initial_state: Normal = Normal.from_yaml(
            CONFIG_PENDULUM / "initial_state.yaml"
        ),
        T: int = 100,
        reference_v: Normal = Normal.from_yaml(
            CONFIG_PENDULUM / "reference_v.yaml"
        ),
        reference_w: Normal = Normal.from_yaml(
            CONFIG_PENDULUM / "reference_w.yaml"
        ),
        r_v_bound: float = 0.062,
        r_w_bound: float = 0.11,
        file_prefix: str = "",
        file_postfix: str = "",
        description: str = "",
        output_folder: str | Path = OUT_FOLDER / "robust_pendulum",
        n_frank_wolfe_iterations: int = 50,
        n_episodes: int = 1000,
        only_disturbances_visualization: bool = False,
        use_linearized_pendulum_in_simulation: bool = False,
    ) -> None:

    # Output folder
    output_folder = Path(output_folder)
    output_folder.mkdir(exist_ok=True)

    # Export physical pendulum
    physical_pendulum.export_yaml(
        output_folder / f"{file_prefix}physical_pendulum{file_postfix}.yaml"
    )

    # Build reference disturbances
    reference_disturbances = StationaryZeroMeanNormalDisturbancesXVW(
        x=initial_state,
        v=reference_v,
        w=reference_w,
        T=T,
    )
    reference_disturbances.export_npz(
        output_folder / f"{file_prefix}xvw_reference{file_postfix}.npz"
    )

    # Physical linear pendulum
    linear_physical_pendulum = \
        LinearizedInvertedPendulum.from_inverted_pendulum(physical_pendulum)
    linear_physical_pendulum.change_horizon(T)

    # Reference linear pendulum
    linear_reference_pendulum = \
        LinearSystemCopyWithDisturbances(
            linear_physical_pendulum,
            reference_disturbances.v_t,
            reference_disturbances.w_t,
        )
    linear_reference_pendulum.change_horizon(T)

    # Physical disturbances
    physical_disturbances = StationaryZeroMeanNormalDisturbancesXVW(
        v=linear_physical_pendulum.v,
        w=linear_physical_pendulum.w,
        x=initial_state,
        T=T,
    )
    physical_disturbances.export_npz(
        output_folder / f"{file_prefix}xvw_physical{file_postfix}.npz"
    )

    if only_disturbances_visualization:
        return

    # LQG controllers
    lqg_physical = \
        LQGZeroMeanController(linear_physical_pendulum, initial_state)

    lqg_reference = \
        LQGZeroMeanController(linear_reference_pendulum, initial_state)

    # Build DR game
    game = DRLinearStationaryZeroMeanGaussianGame(
        linear_reference_pendulum, # The system disturbances are irrelevant here
        xvw_reference=reference_disturbances,
        r_x_bound=0,
        r_v_bound=r_v_bound,
        r_w_bound=r_w_bound,
    )

    # Robust policy and worst-case disturbances files
    robust_policy_file = output_folder /\
        f"{file_prefix}robust_lqg{file_postfix}.npz"
    worst_disturbances_file = output_folder /\
        f"{file_prefix}xvw_worst{file_postfix}.npz"

    robust_policy, worst_disturbances = game.solve_max_min_via_frank_wolfe(
        max_num_iterations=n_frank_wolfe_iterations,
        visualize=True,
        output_html=output_folder /\
            f"{file_prefix}frank_wolfe{file_postfix}.html",
    )
    robust_policy.export_npz(robust_policy_file)
    worst_disturbances.export_npz(worst_disturbances_file)

    # List of controller dictionnaries
    controllers = [
        {
            "name": "Physical LQG",
            "controller": lqg_physical,
            "color": vis.COLOR_PHYSICAL,
            "label": "Physical",
            "disturbances": physical_disturbances,
        },
        {
            "name": "Reference LQG",
            "controller": lqg_reference,
            "color": vis.COLOR_REFERENCE,
            "label": "Reference",
            "disturbances": reference_disturbances,
        },
        {
            "name": "Robust policy",
            "controller": robust_policy,
            "color": vis.COLOR_ROBUST,
            "label": "Robust",
            "disturbances": worst_disturbances,
        },
    ]

    # Build plotly plot layout
    pendulum_simulation = physical_pendulum
    if use_linearized_pendulum_in_simulation:
        pendulum_simulation = linear_physical_pendulum
    plot, episodes = plot_scenario(
        pendulum=pendulum_simulation,
        controllers=controllers,
        initial_state=initial_state,
        simulation_time_horizon=T,
        n_episodes=n_episodes,
    )

    # Save episodes
    for i, episode in enumerate(episodes):
        name = controllers[i]["label"].lower()
        episode.export_npz(
            output_folder / f"{file_prefix}episodes_{name}{file_postfix}.npz"
        )

    # Compute additional information
    worst_case_expected_cost = \
        game.expected_cost(robust_policy, worst_disturbances)

    # Extend plot with additional information
    description_table = vis.game_description_plotly_table(
        game,
        maximum_matrix_dim=4,
        additional_end_variables=[
            r"$\text{Physical disturbance } v$",
            r"$\text{Physical disturbance } w$",
            r"$\text{Worst-case expected cost (linear) } J^\ast$",
            r"$\text{Process } \mathbb{W}(\text{worst-case}, \text{reference})$",
            r"$\text{Process } \mathbb{W}(\text{physical}, \text{reference})$",
            r"$\text{Process } \mathbb{W}(\text{worst-case}, \text{physical})$",
            r"$\text{Measurement } \mathbb{W}(\text{worst-case}, \text{reference})$",
            r"$\text{Measurement } \mathbb{W}(\text{physical}, \text{reference})$",
            r"$\text{Measurement } \mathbb{W}(\text{worst-case}, \text{physical})$",
        ],
        additional_end_values=[
            physical_disturbances.v.latex(max_dim=4),
            physical_disturbances.w.latex(),
            worst_case_expected_cost,
            Normal.wasserstein_distance(
                worst_disturbances.v, reference_disturbances.v
            ),
            Normal.wasserstein_distance(
                physical_disturbances.v, reference_disturbances.v
            ),
            Normal.wasserstein_distance(
                worst_disturbances.v, physical_disturbances.v
            ),
            Normal.wasserstein_distance(
                worst_disturbances.w, reference_disturbances.w
            ),
            Normal.wasserstein_distance(
                physical_disturbances.w, reference_disturbances.w
            ),
            Normal.wasserstein_distance(
                worst_disturbances.w, physical_disturbances.w
            ),
        ],
    )
    plot[1][1] = {
        "title": "Description",
        "traces": description_table,
        "rowspan": 2,
    }

    # Render and save plot
    output_html = output_folder /\
        f"{file_prefix}robust_pendulum{file_postfix}.html"
    title = f"Robust Pendulum ({description})"
    build_plotly_plot(
        plot=plot,
        title=title,
        output_html=output_html,
        open_browser=False,
        hover_mode="closest",
        bar_mode="group",
    )
