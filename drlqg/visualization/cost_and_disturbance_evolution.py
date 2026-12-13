# Typing
from typing import Any, Sequence, Optional

# NumPy
import numpy as np
from numpy.typing import NDArray

# Plotly
import plotly.graph_objects as go

# DR-LQG
from drlqg.distributions import Normal
from drlqg.visualization.normal import normal_2d_ellipse_points

# Utils
from alutils import Color

def cost_evolution_plotly_plot(
        costs: NDArray | list[float],
        *,
        iteration_scaling_factor: float = 1,
        offset: float = 0,
        upper_bounds: Optional[NDArray | list[float]] = None,
        return_gap_plot: bool = False
    ) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:

    # Costs
    cost_scatter = go.Scatter(
        x=offset + np.arange(len(costs)) * iteration_scaling_factor,
        y=costs,
        mode="lines",
        line=dict(color="gray"),
        name="Expected cost",
        hovertemplate="Iterate %{x}<extra>%{y}</extra>",
    )

    traces = [cost_scatter]

    # Upper bounds
    upper_bound_scatter = None
    decreasing_upper_bounds = None
    if upper_bounds is not None:
        if not len(upper_bounds) == len(costs) - 1:
            raise ValueError(
                "The length of `upper_bounds` must be one less than the " +
                "length of `costs`."
            )
        upper_bound_scatter = go.Scatter(
            x=offset + np.arange(len(upper_bounds)) * iteration_scaling_factor,
            y=upper_bounds,
            mode="lines",
            line=dict(color="gray", dash="dot", width=0.5),
            name="Upper bound",
            hovertemplate="Iterate %{x} (upper bound)<extra>%{y}</extra>",
        )

        decreasing_upper_bounds = np.minimum.accumulate(upper_bounds)

        decreasing_upper_bound_scatter = go.Scatter(
            x=offset + np.arange(len(upper_bounds)) * iteration_scaling_factor,
            y=decreasing_upper_bounds,
            mode="lines",
            line=dict(color="gray", dash="dot", width=1.5),
            name="Decreasing upper bound",
            hovertemplate=\
                "Iterate %{x} (accumulated upper bound)<extra>%{y}</extra>",
        )
        traces += [upper_bound_scatter, decreasing_upper_bound_scatter]

    subplot = {
        "title": r"$\text{Expected cost } J(\pi, \mathbb P)$",
        "traces": traces,
        "xlabel": r"$\text{Iteration } k$",
        "ylabel": r"$J(\pi^k, \mathbb P^k)$",
        "shared_x_axis_identifier": 'iterations',
        'xlim': [0, int(len(costs) * iteration_scaling_factor + 0.5)],
    }

    if return_gap_plot:
        if upper_bounds is None:
            raise ValueError(
                "If `return_gap_plot` is True, `upper_bounds` must be provided."
            )
        assert decreasing_upper_bounds is not None

        gap = np.array(decreasing_upper_bounds) - np.array(costs)[:-1] # (N-1,)
        gap = np.maximum(gap, 0) # Ensure non-negative gap

        gap_scatter = go.Scatter(
            x=offset + np.arange(len(gap)) * iteration_scaling_factor,
            y=gap,
            mode="lines",
            line=dict(color="orange", width=1.5),
            name="Convergence gap",
            hovertemplate="Iterate %{x} <extra>%{y}</extra>",
        )

        gap_has_zero = np.any(gap == 0)
        filtered = gap[len(gap)//2:]
        ylim = None
        if gap_has_zero:
            ylim = [max(1e-30, filtered.mean() - 3 * filtered.std()),
                    max(1e-20, filtered.mean() + 3 * filtered.std())]
        gap_subplot = {
            "title": r"$\text{Convergence gap }$",
            "traces": [gap_scatter],
            "xlabel": r"$\text{Iteration } k$",
            "ylabel": r"$\max_{\mathbb P} J(\pi^k, \mathbb P) - J(\pi^k, \mathbb P^k)$",
            "shared_x_axis_identifier": 'iterations',
            'xlim': [0, int(len(gap) * iteration_scaling_factor + 0.5)],
            **({'ylim': ylim} if ylim is not None else {}),
            'log_scale_y': not gap_has_zero,
        }
        return subplot, gap_subplot

    return subplot

def disturbance_evolution_plotly_plots(
        xs: Sequence[Normal],
        x_reference: Normal,
        r_bound: float,
        plain_label: str,
        latex_label: str,
        title: str,
        color: Color,
        *,
        offset: float = 0,
        first_n_iterates: Optional[int] = 25
    ) -> tuple[dict[str, Any], dict[str, Any]]:

    if not len(xs) > 0:
        raise ValueError("The list of disturbances `xs` must be non-empty.")

    # Pick first iterates if requested
    xs_vis = xs
    if first_n_iterates is not None:
        if not isinstance(first_n_iterates, int) or not first_n_iterates >= 1:
            raise ValueError(
                "If provided, `first_n_iterates` must be a positive integer."
            )
        xs_vis = xs[:first_n_iterates]

    # Colors
    color = color.with_opacity(1.)
    color_second = color.complementary_color()
    color_dark = (color / 2).with_opacity(1.)

    # Univariate process disturbance
    if xs_vis[0].dim == 1:
        mu_ref = float(x_reference.mean)
        sigma_ref = x_reference.std
        theta_0 = np.pi/2
        mus, sigmas = [], []
        if sigma_ref < r_bound:
            theta_0 = np.arcsin(sigma_ref / r_bound)
            delta = np.cos(theta_0) * r_bound
            mus.extend(np.linspace(mu_ref - delta, mu_ref + delta, 100))
            sigmas.extend(np.linspace(0, 0, 100))
        theta = np.linspace(-theta_0, np.pi + theta_0, 100)
        mus.extend(mu_ref + np.cos(theta) * r_bound)
        sigmas.extend(sigma_ref + np.sin(theta) * r_bound)

        trace_feasible = go.Scatter(
            x=mus, y=sigmas,
            fill="toself", fillcolor=color.rgba_string(0.2),
            line=dict(color=color.rgba_string()),
            name=f"Feasible {plain_label}",
        )

        trace_reference = go.Scatter(
            x=[mu_ref], y=[sigma_ref],
            mode="markers",
            marker=dict(size=10, color=color_dark.rgb_string()),
            name=f"Reference {plain_label}",
            hovertemplate=f"Reference {plain_label}" + \
                            "<extra>(%{x}, %{y})</extra>",
        )

        hover_indices = [f"{i+offset}" for i in range(len(xs_vis))]
        trace_iterates = go.Scatter(
            x=[float(x.mean) for x in xs_vis],
            y=[np.sqrt(float(x.cov)) for x in xs_vis],
            mode="lines+markers",
            line=dict(color="rgba(100, 100, 100, 50)", dash="dot"),
            marker=dict(symbol="x", color="black", size=6),
            name=f"Iterate {plain_label}",
            hovertext=hover_indices,
            hoverinfo="text",
            hovertemplate="Iterate %{hovertext}<extra>(%{x}, %{y})</extra>",
        )

        trace_ruler_horizontal = go.Scatter(
            x=[mu_ref - r_bound, mu_ref + r_bound],
            y=[sigma_ref, sigma_ref],
            mode="lines",
            line=dict(color=color_dark.rgba_string(0.4), dash="longdash",
                      width=0.8),
            hoverinfo="skip",
            showlegend=False,
        )

        trace_ruler_vertical = go.Scatter(
            x=[mu_ref, mu_ref],
            y=[max(0, sigma_ref - r_bound), sigma_ref + r_bound],
            mode="lines",
            line=dict(color=color_dark.rgba_string(0.4), dash="longdash",
                      width=0.8),
            hoverinfo="skip",
            showlegend=False,
        )

        traces_graph = [trace_ruler_horizontal, trace_ruler_vertical,
                        trace_feasible, trace_reference, trace_iterates]

        # Evolution subplot
        trace_evolution_mean = go.Scatter(
            x=np.arange(len(xs)) + offset,
            y=[float(x.mean) for x in xs],
            mode="lines",
            line=dict(color=color.rgb_string()),
            name=f"Mean {plain_label}",
        )

        trace_evolution_mean_ref = go.Scatter(
            x=[0 + offset, len(xs)-1 + offset],
            y=[mu_ref]*2,
            mode="lines",
            line=dict(color=color.rgb_string(), dash="dot"),
            name=f"Mean {plain_label} reference",
        )

        trace_evolution_std = go.Scatter(
            x=np.arange(len(xs)) + offset,
            y=[np.sqrt(float(x.cov)) for x in xs],
            mode="lines",
            line=dict(color=color_second.rgb_string()),
            name=f"Std {plain_label}",
        )

        trace_evolution_std_ref = go.Scatter(
            x=[0 + offset, len(xs)-1 + offset],
            y=[sigma_ref]*2,
            mode="lines",
            line=dict(color=color_second.rgb_string(), dash="dot"),
            name=f"Std {plain_label} reference",
        )

        subplot_evolution = {
            "title": title,
            "traces": [trace_evolution_mean, trace_evolution_mean_ref,
                       trace_evolution_std, trace_evolution_std_ref],
            "xlabel": r"$\text{Iteration } k$",
            "ylabel": rf"$||\mathbb E[{latex_label}]||$",
            "secondary_ylabel": r"$\sqrt{\mathrm{COV}[" + \
                                f"{latex_label}" + r"]}$",
            "secondary_y_axis_trace_idx": [2, 3],
            "shared_x_axis_identifier": 'iterations',
        }

    # Multivariate process disturbance v
    else:
        points_mean, points_2std, projection = normal_2d_ellipse_points(
            normals=xs_vis,
            num_points=256,
            return_projection=True,
        ) # (N, S, 2)

        # Build traces
        traces_front = []
        traces_back = []
        for i in range(len(xs_vis)):

            # Interpolate color
            t = 1 if len(xs_vis) == 1 else i / (len(xs_vis) - 1)
            color_i = Color.interpolate(color_dark, color, t)
            color_fill_i = color_i.with_opacity(min(1.3/len(xs_vis), 1.))

            mu_trace = go.Scatter(
                x=[points_mean[i, 0]],
                y=[points_mean[i, 1]],
                mode="markers",
                marker=dict(
                    size=5,
                    color=color_i.rgba_string(),
                    opacity=0.7,
                    symbol="cross",
                ),
                name=f"Iterate {i+offset}: mean",
                hovertemplate=f"Iterate {i+offset}<extra>Mean</extra>",
            )
            traces_front.append(mu_trace)

            ellipse_2std_border_trace = go.Scatter(
                x=points_2std[i, :, 0], y= points_2std[i, :, 1],
                mode="lines",
                line=dict(
                    width=1,
                    color=color_i.rgba_string(),
                ),
                name=f"Iterate {i+offset}: Gaussian 2-std",
                hovertemplate=f"Iterate {i+offset}<extra>" + \
                              f"Gaussian 2-std</extra>",
            )
            traces_front.append(ellipse_2std_border_trace)

            ellipse_2std_fill_trace = go.Scatter(
                x=points_2std[i, :, 0], y= points_2std[i, :, 1],
                line=dict(width=0),
                fill="toself", fillcolor=color_fill_i.rgba_string(),
                showlegend=False,
                hoverinfo="skip",
            )
            traces_front.append(ellipse_2std_fill_trace)

        traces_graph = traces_back + traces_front

        points_mean, points_2std_ref = normal_2d_ellipse_points(
            x_reference, projection=projection
        )

        ellipse_2std_border_trace_ref = go.Scatter(
            x=points_2std_ref[:, 0], y= points_2std_ref[:, 1],
            mode="lines",
            line=dict(
                width=2,
                color=color_dark.rgb_string(),
                dash="dot",
            ),
            name=f"Reference {plain_label}: Gaussian 2-std",
            hovertemplate=\
                f"Reference {plain_label}<extra>Gaussian 2-std</extra>",
        )
        traces_graph.append(ellipse_2std_border_trace_ref)

        # Evolution subplot
        trace_evolution_mean = go.Scatter(
            x=np.arange(len(xs)),
            y=[np.linalg.norm(x.mean) for x in xs],
            mode="lines",
            line=dict(color=color.rgb_string()),
            name=f"Mean {plain_label}",
        )

        trace_evolution_mean_ref = go.Scatter(
            x=[0, len(xs)-1],
            y=[np.linalg.norm(x_reference.mean)]*2,
            mode="lines",
            line=dict(color=color.rgb_string(), dash="dot"),
            name=f"Mean {plain_label} reference",
        )

        trace_evolution_cov = go.Scatter(
            x=np.arange(len(xs)),
            y=[np.trace(x.cov) for x in xs],
            mode="lines",
            line=dict(color=color_second.rgb_string()),
            name=f"Covariance trace {plain_label}",
        )

        trace_evolution_cov_ref = go.Scatter(
            x=[0, len(xs)-1],
            y=[np.trace(x_reference.cov)]*2,
            mode="lines",
            line=dict(color=color_second.rgb_string(), dash="dot"),
            name=f"Covariance trace {plain_label} reference",
        )

        subplot_evolution = {
            "title": title,
            "traces": [trace_evolution_mean, trace_evolution_mean_ref,
                       trace_evolution_cov, trace_evolution_cov_ref],
            "xlabel": r"$\text{Iteration } k$",
            "ylabel": rf"$||\mathbb E[{latex_label}]||$",
            "secondary_ylabel": \
                r"$\text{tr}(\mathrm{COV}[" + f"{latex_label}" + "])$",
            "secondary_y_axis_trace_idx": [2, 3],
            "shared_x_axis_identifier": 'iterations',
        }

    # Build subplot
    if xs[0].dim == 1:
        labels = {
            "xlabel": rf"$||\mathbb E[{latex_label}]||$",
            "ylabel": r"$\sqrt{\mathrm{COV}[" + f"{latex_label}" + r"]}$",
        }
    elif xs[0].dim == 2:
        labels = {
            "xlabel": r"${" + f"{latex_label}" + r"}_1$",
            "ylabel": r"${" + f"{latex_label}" + r"}_2$",
        }
    else:
        labels = {
            "xlabel": r"${" + f"{latex_label}" + r"}_{\text{proj}, 1}$",
            "ylabel": r"${" + f"{latex_label}" + r"}_{\text{proj}, 2}$",
        }

    subplot_graph = {
        "title": title,
        "traces": traces_graph,
        "equal_aspect_ratio": True
    } | labels

    return subplot_graph, subplot_evolution
