# Typing
from typing import cast, Dict

# NumPy
import numpy as np

# Python
from pathlib import Path

# Plotly
import plotly.graph_objects as go

# DR-LQG
from drlqg.distributions import Normal
from drlqg.controllers import Controller, ClippedController
from drlqg.simulation import Simulation, Episodes
from drlqg.disturbances import StationaryZeroMeanNormalDisturbancesXVW
import drlqg.visualization as vis
from drlqg.utils import OUT_FOLDER

# DR-LQG Pendulum
from drlqg.examples.pendulum.inverted_pendulum import InvertedPendulum
from drlqg.examples.pendulum.utils import plot_pendulum_process_disturbance

# Utils
from alutils import get_logger, Color
from alutils.plotly import PlotLayout
logger = get_logger(__name__)

def plot_scenario(
        pendulum: InvertedPendulum,
        controllers: list[Dict[str, Controller | str | Color | StationaryZeroMeanNormalDisturbancesXVW]],
        initial_state: Normal,
        *,
        simulation_time_horizon: int = 500,
        n_episodes: int = 10,
    ) -> tuple[PlotLayout, list[Episodes]]:

    # Episodes lists
    episodes_lists = []

    # Traces lists
    process_x_theta_scatters = []
    process_x_xdot_scatters = []
    process_theta_thetadot_scatters = []
    measurement_scatters = []
    balancing_time_histograms = []
    cost_histograms = []
    theta_traces = []

    for controller_dict in controllers:

        # Unpack controller dictionary
        controller = cast(Controller, controller_dict["controller"])
        disturbances = cast(
            StationaryZeroMeanNormalDisturbancesXVW,
            controller_dict["disturbances"]
        )
        color = cast(Color, controller_dict["color"])
        name = cast(str, controller_dict["name"])
        label = cast(str, controller_dict["label"])
        line = dict(color=color.hex, width=2)

        # Process disturbance v
        process_x_theta, process_x_xdot, process_theta_thetadot = \
            plot_pendulum_process_disturbance(
                disturbances.v,
                label,
                line=line,
                fill=color.with_opacity(0.2),
            )

        process_x_theta_scatters.extend(process_x_theta)
        process_x_xdot_scatters.extend(process_x_xdot)
        process_theta_thetadot_scatters.extend(process_theta_thetadot)

        # Measurement disturbance w
        _, points_2std = vis.normal_2d_ellipse_points(
            normals=disturbances.w,
            num_points=256,
        ) # (2,), (S, 2)

        scatter_measurement = go.Scatter(
            x=points_2std[:, 0], y=points_2std[:, 1],
            mode="lines",
            line=line,
            name=name,
        )
        measurement_scatters.append(scatter_measurement)

        # Run simulation
        controller_clipped = ClippedController(controller, 1e6)
        simulation = Simulation(
            pendulum,
            controller_clipped,
            initial_state,
            simulation_time_horizon,
        )
        episodes = simulation.run_n_episodes(n_episodes)
        episodes_lists.append(episodes)

        # Compute balancing time and successful balancing mask
        balancing_time, _, _ = pendulum.compute_balancing_metrics(episodes)

        # Compute average cost per second balancing
        _, _, avg_cost_per_second_balancing = \
            pendulum.compute_balancing_metrics(episodes)

        # Balancing time histogram
        balancing_time_histogram = go.Histogram(
            x=balancing_time,
            histnorm="probability",
            name=label,
            xbins=dict(
                start=0,
                end=simulation_time_horizon * pendulum.dt,
                size=simulation_time_horizon * pendulum.dt / 30,
            ),
            marker=dict(color=color.rgba_string(0.5), line=dict(width=0)),
        )
        balancing_time_histograms.append(balancing_time_histogram)

        # Cost histogram
        cost_histogram = go.Histogram(
            x=avg_cost_per_second_balancing,
            histnorm="probability",
            name=label,
            nbinsx=30,
            marker=dict(color=color.rgba_string(0.5), line=dict(width=0))
        )
        cost_histograms.append(cost_histogram)

        # Pendulum angle traces
        theta_controller_traces = pendulum.plot_theta_episodes_traces(
            episodes, color=color
        )
        theta_traces.append(theta_controller_traces)

    # Plot layout
    def decapitalize(s: str) -> str:
        if len(s) == 0: return s
        return s[0].lower() + s[1:]

    plot = [
        [
            {
                "title": r"$\text{Process disturbance } v \text{ in }(x, \theta)$",
                "traces": process_x_theta_scatters,
                "xlabel": r"$x$",
                "ylabel": r"$\theta$",
            },
            {
                "title": r"$\text{Measurement disturbance } w$",
                "traces": measurement_scatters,
                "xlabel": r"$x$",
                "ylabel": r"$\theta$",
            }
        ],
        [
            {
                "title": r"$\text{Process disturbance } v \text{ in }(x, \dot x)$",
                "traces": process_x_xdot_scatters,
                "xlabel": r"$x$",
                "ylabel": r"$\dot x$",
            },
            None
        ],
        [
            {
                "title": r"$\text{Process disturbance } v \text{ in }(\theta, \dot \theta)$",
                "traces": process_theta_thetadot_scatters,
                "xlabel": r"$\theta$",
                "ylabel": r"$\dot \theta$",
            },
            None
        ],
        [
            {
                "title": "Balancing times",
                "traces": balancing_time_histograms,
                "xlabel": "Balancing time [s]",
                "xlim": [0, simulation_time_horizon * pendulum.dt],
            },
            {
                "title": "Average cost while balancing",
                "traces": cost_histograms,
                "xlabel": "Average cost while balancing",
                "xlim": [
                    min(histogram.x.min() for histogram in cost_histograms),
                    max(histogram.x.max() for histogram in cost_histograms)
                ],
            }
        ],
    ] \
    + \
    [
        [
            {
                "title": f"Balancing times for {decapitalize(controller_dict['name'])}",
                "traces": balancing_time_histograms[i],
                "xlabel": "Balancing time [s]",
                "xlim": [0, simulation_time_horizon * pendulum.dt],
            },
            {
                "title": f"Average cost while balancing for {decapitalize(controller_dict['name'])}",
                "traces": cost_histograms[i],
                "xlabel": "Average cost while balancing",
                "xlim": [
                    min(histogram.x.min() for histogram in cost_histograms),
                    max(histogram.x.max() for histogram in cost_histograms)
                ],
            }
        ] for i, controller_dict in enumerate(controllers)
    ] \
    + \
    [
        [
            {
                "title": f"Pendulum angle for {decapitalize(controller_dict['name'])}",
                "traces": theta_traces[i],
                "xlabel": r"$\text{time } t \text{ [s]}$",
                "ylabel": r"$\theta \text{ [°]}$",
                "xlim": [0, simulation_time_horizon * pendulum.dt],
                "ylim": [-95, 95],
                "shared_x_axis_identifier": "time",
            }

        ] for i, controller_dict in enumerate(controllers)
    ]

    return plot, episodes_lists
