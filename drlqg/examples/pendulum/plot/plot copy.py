# NumPy
import numpy as np

# Python
from pathlib import Path

# Plotly
import plotly.graph_objects as go

# DR-LQG
from drlqg.simulation import Simulation
from drlqg.examples.pendulum.linearized_inverted_pendulum import \
    LinearizedInvertedPendulum

# Utils
from alutils.plotly import build_plotly_plot

def plot_pendulum(
        simulation: Simulation,
        max_simulation_time: float = 20,
        title: str = "Inverted Pendulum",
        output_html: Path | str = Path("out") / "pendulum.html",
        open_browser: bool = False,
        n_episodes: int = 100,
    ) -> None:

    # Unpack the simulation
    pendulum: LinearizedInvertedPendulum = simulation.system
    if not simulation.timestep == 0:
        raise ValueError("The simulation timestep must be zero.")
    if not isinstance(pendulum, LinearizedInvertedPendulum):
        raise ValueError("The system must be an InvertedPendulum instance.")

    # Time parameters
    T = pendulum.time_horizon
    if np.isinf(T): T = int(max_simulation_time / pendulum.dt)
    if T == 0: raise ValueError("The time horizon can't be zero.")

    # Set maximum number of simulation timesteps
    simulation.__simulation_time_horizon = T

    # Simulation
    states, control_inputs, accumulated_cost = [], [], []
    for _ in range(T):
        accumulated_cost.append(simulation.system.accumulated_cost)
        states.append(pendulum.state) # x_t
        u = simulation.step() # u_t
        if isinstance(u, np.ndarray): u = u.item()
        control_inputs.append(u)
        # Stop simulation if the pendulum angle gets too large
        if np.abs(pendulum.state[2]) > np.deg2rad(90):
            break

    episode = simulation.run_episode()

    # Values for plotting
    states = np.array(states) # (T, 4)
    control_inputs = np.array(control_inputs) # (T,)
    time = np.arange(T) * pendulum.dt # (T,)
    time_including_T = np.arange(T+1) * pendulum.dt # (T+1,)

    # Scatter plots
    x = go.Scatter(
        x=time, y=states[:, 0],
        mode="lines", name="x", line=dict(color="blue")
    )
    x_dot = go.Scatter(
        x=time, y=states[:, 1],
        mode="lines", name="x_dot", line=dict(color="blue", dash="dash")
    )
    theta = go.Scatter(
        x=time, y=np.rad2deg(states[:, 2]),
        mode="lines", name="theta", line=dict(color="green")
    )
    theta_dot = go.Scatter(
        x=time, y=np.rad2deg(states[:, 3]),
        mode="lines", name="theta_dot", line=dict(color="green", dash="dash")
    )
    u = go.Scatter(
        x=time, y=control_inputs,
        mode="lines", name="u", line=dict(color="orange")
    )
    cost = go.Scatter(
        x=time, y=accumulated_cost,
        mode="lines", name="cost", line=dict(color="gray")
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
            x=time_including_T, y=episodes[i].accumulated_costs, mode="lines",
            name=f"run {i}",
            line=dict(color="gray"), opacity=0.5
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
