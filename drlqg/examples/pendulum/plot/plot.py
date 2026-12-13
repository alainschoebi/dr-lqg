# NumPy
import numpy as np
from numpy.typing import NDArray

# Python
from pathlib import Path

# Plotly
import plotly.graph_objects as go

# DR-LQG
from drlqg.simulation import Simulation
from drlqg.examples.pendulum.inverted_pendulum import InvertedPendulum
from drlqg.utils import OUT_FOLDER

# DR-LQG Pendulum
from drlqg.examples.pendulum.config import COLOR_CART, COLOR_PENDULUM, \
    COLOR_FORCE

# Utils
from alutils.plotly import build_plotly_plot

def plot_pendulum(
        simulation: Simulation,
        max_simulation_time: float = 20,
        title: str = "Inverted Pendulum",
        output_html: Path | str = OUT_FOLDER / "pendulum.html",
        open_browser: bool = False,
        n_episodes: int = 100,
    ) -> None:

    # Unpack the simulation
    pendulum = simulation.system
    if not simulation.timestep == 0:
        raise ValueError("The simulation timestep must be zero.")
    if not isinstance(pendulum, InvertedPendulum):
        raise ValueError("The system must be an InvertedPendulum instance.")

    # Time parameters
    T = pendulum.time_horizon
    if np.isinf(T): T = int(max_simulation_time / pendulum.dt)
    if T == 0: raise ValueError("The time horizon can't be zero.")
    T = min(T, simulation.simulation_time_horizon)

    # Set maximum number of simulation timesteps
    simulation.set_simulation_time_horizon(T)

    # Run simulation episode
    episode = simulation.run_episode()

    # Values for plotting
    states = episode.states[:-1] # (T, 4)
    control_inputs = episode.control_inputs[:, 0] # (T,)
    T = len(episode)
    time = np.arange(T) * pendulum.dt # (T,)
    time_including_T = np.arange(T+1) * pendulum.dt # (T+1,)

    # Scatter plots
    x = go.Scatter(
        x=time, y=states[:, 0],
        mode="lines", name="x",
        line=dict(color=COLOR_CART.hex)
    )
    x_dot = go.Scatter(
        x=time, y=states[:, 1],
        mode="lines", name="x_dot",
        line=dict(color=COLOR_CART.hex, dash="dash")
    )
    theta = go.Scatter(
        x=time, y=np.rad2deg(states[:, 2]),
        mode="lines", name="theta",
        line=dict(color=COLOR_PENDULUM.hex)
    )
    theta_dot = go.Scatter(
        x=time, y=np.rad2deg(states[:, 3]),
        mode="lines", name="theta_dot",
        line=dict(color=COLOR_PENDULUM.hex, dash="dash")
    )
    u = go.Scatter(
        x=time, y=control_inputs,
        mode="lines", name="u",
        line=dict(color=COLOR_FORCE.hex)
    )

    # Cost histogram
    simulation.reset()
    episodes = simulation.run_n_episodes(n_episodes)
    total_costs = episodes.total_costs # (n_episodes,)
    cost_histogram = go.Histogram(
        x=total_costs, histnorm="probability", name="cost", nbinsx=30,
        marker=dict(color="lightgray", line=dict(color="black", width=1))
    )

    cost_evolution_traces = [
        go.Scatter(
            x=time_including_T,
            y=episodes[i].accumulated_costs,
            mode="lines",
            name=f"run {i}",
            line=dict(color="gray"),
            opacity=0.5,
            hoverinfo="skip",
        ) for i in range(n_episodes)
    ]

    # Plot layout
    plot = [
        [
            {
                "title": "Cart position and velocity",
                "traces": [x, x_dot],
                "colspan": 2,
                "xlabel": r"$\text{time } t \text{ [s]}$",
                "ylabel": r"$x \text{ [m]}$",
                "secondary_ylabel": r"$\dot x \text{ [m/s]}$",
                "secondary_y_axis_trace_idx": [1],
                "shared_x_axis_identifier": 'time',
            },
        ],
        [
            {
                "title": "Pendulum angle and angular velocity",
                "traces": [theta, theta_dot],
                "colspan": 2,
                "xlabel": r"$\text{time } t \text{ [s]}$",
                "ylabel": r"$\theta \text{ [°]}$",
                "secondary_ylabel": r"$\dot \theta \text{ [°/s]}$",
                "secondary_y_axis_trace_idx": [1],
                "shared_x_axis_identifier": 'time',
            },
        ],
        [
            {
                "title": "Pendulum angle and control input",
                "traces": [u, theta],
                "colspan": 2,
                "xlabel": r"$\text{time } t \text{ [s]}$",
                "ylabel": r"$u \text{ [N]}$",
                "secondary_ylabel": r"$\theta \text{ [°]}$",
                "secondary_y_axis_trace_idx": [1],
                "shared_x_axis_identifier": 'time',
            }

        ],
        [
            {
                "title": f"Cost distribution for {n_episodes} runs (mean={np.mean(total_costs):.2f})",
                "traces": [cost_histogram],
                "xlabel": r"$\text{Total cost}$",
                "ylabel": r"$\text{Probability}$",
            },
            {
                "title": f"Cost evolution for {n_episodes} runs",
                "traces": cost_evolution_traces,
                "xlabel": r"$\text{time } t \text{ [s]}$",
                "ylabel": r"$\text{Accumulated cost}$",
            }
        ],
    ]

    build_plotly_plot(plot, title=title, output_html=output_html,
                      open_browser=open_browser)

def plot_pendulum_trajectories(
        simulation: Simulation,
        title: str = "Inverted Pendulum Trajectories",
        output_html: Path | str = OUT_FOLDER / "pendulum_trajectories.html",
        open_browser: bool = False,
        n_episodes: int = 100,
    ) -> None:

    # Unpack the simulation
    pendulum = simulation.system
    if not isinstance(pendulum, InvertedPendulum):
        raise ValueError("The system must be an InvertedPendulum instance.")
    if np.isinf(simulation.simulation_time_horizon):
        raise ValueError("The simulation must have a finite time horizon.")

    # Run simulation episodes
    episodes = simulation.run_n_episodes(n_episodes)

    # Compute balancing time and successful balancing mask
    balancing_time, balancing_mask, _ = \
        pendulum.compute_balancing_metrics(episodes)
    keeps_balancing = balancing_mask[:, -1]  # (n_episodes,)

    # Cost histogram
    total_costs = episodes.total_costs.copy() # (n_episodes,)
    total_costs[~keeps_balancing] = np.nan # set to NaN if not balancing anymore
    cost_histogram = go.Histogram(
        x=total_costs,
        histnorm="probability",
        name="cost",
        nbinsx=30,
        marker=dict(color="lightgray", line=dict(color="black", width=1))
    )

    # Balancing time histogram
    balancing_time_histogram = go.Histogram(
        x=balancing_time,
        histnorm="probability",
        name="balancing time",
        nbinsx=30,
        marker=dict(color="lightblue", line=dict(color="black", width=1))
    )

    # Time ticks
    T = episodes.T
    time = np.arange(T) * pendulum.dt # (T,)
    time_including_T = np.arange(T+1) * pendulum.dt # (T+1,)

    x = episodes.states[:, :, 0].copy()
    x[~balancing_mask] = np.nan
    x_traces = [
        go.Scatter(
            x=time_including_T,
            y=x[i],
            mode="lines",
            line=dict(color=COLOR_CART.hex, width=1),
            opacity=0.5,
            hoverinfo="skip",
        ) for i in range(len(episodes))
    ]

    theta = episodes.states[:, :, 2].copy()
    theta[~balancing_mask] = np.nan
    theta_traces = [
        go.Scatter(
            x=time_including_T,
            y=np.rad2deg(theta[i]),
            mode="lines",
            line=dict(color=COLOR_PENDULUM.hex, width=1),
            opacity=0.5,
            hoverinfo="skip",
        ) for i in range(len(episodes))
    ]
    ANGLE_THRESHOLD = np.deg2rad(90)
    theta_traces.extend(
        [
            go.Scatter(
                x=[0, (episodes.T + 1) * pendulum.dt],
                y=[threshold, threshold],
                mode="lines",
                line=dict(color=COLOR_PENDULUM.hex, width=0.5, dash="dash"),
                name=f"{threshold}° balance threshold",
            )
            for threshold in [-ANGLE_THRESHOLD, +ANGLE_THRESHOLD]
        ]
    )

    u = episodes.control_inputs[:, :, 0].copy()
    u[~balancing_mask[:, -1]] = np.nan
    u_traces = [
        go.Scatter(
            x=time,
            y=u[i],
            mode="lines",
            line=dict(color=COLOR_PENDULUM.hex, width=1),
            opacity=0.5,
            hoverinfo="skip",
        ) for i in range(len(episodes))
    ]

    costs = episodes.accumulated_costs.copy()
    costs[~balancing_mask] = np.nan
    cost_evolution_traces = [
        go.Scatter(
            x=time_including_T,
            y=costs[i],
            mode="lines",
            line=dict(color="gray"),
            opacity=0.5,
            hoverinfo="skip",
        ) for i in range(len(episodes))
    ]

    # Plot layout
    plot = [
        [
            {
                "title": "Cart position",
                "traces": x_traces,
                "colspan": 2,
                "xlabel": r"$\text{time } t \text{ [s]}$",
                "ylabel": r"$x \text{ [m]}$",
                "shared_x_axis_identifier": 'time',
            },
        ],
        [
            {
                "title": "Pendulum angle",
                "traces": theta_traces,
                "colspan": 2,
                "xlabel": r"$\text{time } t \text{ [s]}$",
                "ylabel": r"$\theta \text{ [°]}$",
                "shared_x_axis_identifier": 'time',
            },
        ],
        [
            {
                "title": "Control input",
                "traces": u_traces,
                "colspan": 2,
                "xlabel": r"$\text{time } t \text{ [s]}$",
                "ylabel": r"$u \text{ [N]}$",
                "shared_x_axis_identifier": 'time',
            }

        ],
        [
            {
                "title": f"Cost distribution for {sum(keeps_balancing)} balancing runs (mean={np.mean(total_costs[keeps_balancing]):.2f})",
                "traces": [cost_histogram],
                "xlabel": r"$\text{Total cost}$",
                "ylabel": r"$\text{Probability}$",
            },
            {
                "title": f"Cost evolution for {n_episodes} runs",
                "traces": cost_evolution_traces,
                "xlabel": r"$\text{time } t \text{ [s]}$",
                "ylabel": r"$\text{Accumulated cost}$",
                "shared_x_axis_identifier": 'time',
            }
        ],
        [
            {
                "title": f"Balancing time distribution for {n_episodes} runs (mean={np.mean(balancing_time):.2f}s)",
                "traces": [balancing_time_histogram],
                "xlabel": r"$\text{Balancing time } t \text{ [s]}$",
                "ylabel": r"$\text{Probability}$",
                "ylim": [0, 1],
            },
        ]
    ]

    build_plotly_plot(
        plot,
        title=title,
        output_html=output_html,
        open_browser=open_browser
    )
