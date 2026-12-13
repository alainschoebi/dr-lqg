# Typing
from typing import Any, Dict, cast

# Plotly
import plotly.graph_objects as go

# DR-LQG
from drlqg.distributions import Normal
from drlqg import visualization as vis

# DR-LQG Pendulum
from drlqg.examples.pendulum.utils import plot_pendulum_process_disturbance

# Filter out keys with None values
def filter_out_none_values(dictionnary: Dict[str, Any]) -> Dict[str, object]:
    return {k : v for k, v in dictionnary.items() if v is not None}

def visualize(
        process_disturbances: list[Dict[str, Normal | str | Dict]],
        measurement_disturbances: list[Dict[str, Normal | str | Dict]],
    ) -> list[list[Dict[str, str | list[go.Scatter]]]]:

    process_x_theta_traces = []
    process_x_xdot_traces = []
    process_theta_thetadot_traces = []

    for disturbance in process_disturbances:
        normal = cast(Normal, disturbance["normal"])
        name = cast(str, disturbance["name"])
        line_style = cast(Dict, disturbance.get("line_style", {}))
        hovertemplate = disturbance.get("hovertemplate", None)

        # Process disturbance v
        process_x_theta, process_x_xdot, process_theta_thetadot = \
            plot_pendulum_process_disturbance(
                normal,
                name,
                line=line_style,
                kwargs = filter_out_none_values({
                    "hovertemplate": hovertemplate,
                }),
            )

        process_x_theta_traces.extend(process_x_theta)
        process_x_xdot_traces.extend(process_x_xdot)
        process_theta_thetadot_traces.extend(process_theta_thetadot)

    traces_measurement = []
    for disturbance in measurement_disturbances:
        normal = cast(Normal, disturbance["normal"])
        name = disturbance["name"]
        line_style = disturbance.get("line_style", {})
        hovertemplate = disturbance.get("hovertemplate", None)

        _, points_2std = vis.normal_2d_ellipse_points(
            normals=normal,
            num_points=256,
        ) # (2,), (S, 2)

        scatter = go.Scatter(
            x=points_2std[:, 0], y=points_2std[:, 1],
            mode="lines",
            line=line_style,
            name=name,
            **(filter_out_none_values({
                "hovertemplate": hovertemplate,
            }))
        )
        traces_measurement.append(scatter)

    # Plot layout
    # TODO shared-axis...
    plot = [
        [
            {
                "title": r"$\text{Process disturbance } v \text{ in }(x, \theta)$",
                "traces": process_x_theta_traces,
                "xlabel": r"$x$",
                "ylabel": r"$\theta$",
                "shared_x_axis_identifier": "process_x",
                "shared_y_axis_identifier": "process_theta",
            },
            {
                "title": r"$\text{Measurement disturbance } w$",
                "traces": traces_measurement,
                "xlabel": r"$x$",
                "ylabel": r"$\theta$",
            }
        ],
        [
            {
                "title": r"$\text{Process disturbance } v \text{ in }(x, \dot x)$",
                "traces": process_x_xdot_traces,
                "xlabel": r"$x$",
                "ylabel": r"$\dot x$",
                "shared_x_axis_identifier": "process_x",
            },
            None
        ],
        [
            {
                "title": r"$\text{Process disturbance } v \text{ in }(\theta, \dot \theta)$",
                "traces": process_theta_thetadot_traces,
                "xlabel": r"$\theta$",
                "ylabel": r"$\dot \theta$",
                "shared_x_axis_identifier": "process_theta",
            }
        ]
    ]
    return plot
