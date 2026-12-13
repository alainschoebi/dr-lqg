# Typing
from typing import Dict, Optional

# NumPy
import numpy as np

# Ploty
import plotly.graph_objects as go

# DR-LQG
from drlqg.distributions import Normal
import drlqg.visualization as vis

# DR-LQG Pendulum
from drlqg.examples.pendulum.inverted_pendulum import InvertedPendulum

# Utils
from alutils import Color

def plot_pendulum_process_disturbance(
        v: Normal,
        name: str,
        line: Dict,
        *,
        fill: Optional[Color] = None,
        kwargs: Dict = {},
    ) -> tuple[list[go.Scatter], list[go.Scatter], list[go.Scatter]]:

    # Process noise v assertions
    if not v.dim == 4:
        raise ValueError(
            "The process disturbance `v` must be a 4-dimensional Normal "
            "distribution over `(x, x_dot, theta, theta_dot)`."
        )
    if not np.all(v.mean == 0):
        raise ValueError(
            "The process disturbance `v` must have zero mean."
        )

    def scatter(normal: Normal) -> list[go.Scatter]:

        _, points_2std = vis.normal_2d_ellipse_points(
            normals=normal,
            num_points=256,
        )

        scatter_2std = go.Scatter(
            x=points_2std[:, 0],
            y=points_2std[:, 1],
            mode="lines",
            line=line,
            name=name,
            **kwargs,
        )

        if fill is None:
            return [scatter_2std]

        scatter_fill = go.Scatter(
            x=points_2std[:, 0],
            y=points_2std[:, 1],
            line=dict(width=0),
            fill="toself", fillcolor=fill.rgba_string(),
            showlegend=False,
            hoverinfo="skip",
        )

        return [scatter_2std, scatter_fill]

    # Process disturbance in (x, theta)
    idx = [InvertedPendulum.X, InvertedPendulum.THETA]
    normal_x_theta = Normal(v.mean[idx], v.cov[idx, :][:, idx])

    # Process disturbance in (x, x_dot)
    idx = [InvertedPendulum.X, InvertedPendulum.X_DOT]
    normal_x_xdot = Normal(v.mean[idx], v.cov[idx, :][:, idx])

    # Process disturbance in (theta, theta_dot)
    idx = [InvertedPendulum.THETA, InvertedPendulum.THETA_DOT]
    normal_theta_thetadot = Normal(v.mean[idx], v.cov[idx, :][:, idx])

    return (
        scatter(normal_x_theta),
        scatter(normal_x_xdot),
        scatter(normal_theta_thetadot),
    )

def plot_pendulum_measurement_disturbance(
        w: Normal,
        name: str,
        line: Dict,
        *,
        fill: Optional[Color] = None,
        kwargs: Dict = {},
    ) -> list[go.Scatter]:

    # Measurement noise w assertions
    if not w.dim == 2:
        raise ValueError(
            "The measurement disturbance `w` must be a 2-dimensional Normal "
            "distribution over `(x, theta)`."
        )
    if not np.all(w.mean == 0):
        raise ValueError(
            "The measurement disturbance `w` must have zero mean."
        )

    _, points_2std = vis.normal_2d_ellipse_points(
        normals=w,
        num_points=256,
    )

    scatter_2std = go.Scatter(
        x=points_2std[:, 0],
        y=points_2std[:, 1],
        mode="lines",
        line=line,
        name=name,
        **kwargs,
    )

    if fill is None:
        return [scatter_2std]

    scatter_fill = go.Scatter(
        x=points_2std[:, 0],
        y=points_2std[:, 1],
        line=dict(width=0),
        fill="toself", fillcolor=fill.rgba_string(),
        showlegend=False,
        hoverinfo="skip",
    )

    return [scatter_2std, scatter_fill]
