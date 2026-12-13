# NumPy
import numpy as np
from numpy.typing import NDArray

# Python
from pathlib import Path

# Plotly
import plotly.graph_objects as go

# DR-LQG
from drlqg.distributions import Normal
from drlqg.disturbances import StationaryZeroMeanNormalDisturbancesXVW
from drlqg.controllers import LQGZeroMeanController
from drlqg.simulation import Simulation, Episodes
from drlqg.game import DRLinearStationaryZeroMeanGaussianGame
from drlqg.utils import OUT_FOLDER
from drlqg.visualization import COLOR_ROBUST, COLOR_REFERENCE, COLOR_PHYSICAL

# DR-LQG Pendulum
from drlqg.examples.pendulum.inverted_pendulum import InvertedPendulum
from drlqg.examples.pendulum.linearized_inverted_pendulum import \
    LinearizedInvertedPendulum
from drlqg.examples.pendulum.config import CONFIG_PENDULUM
from other.pendulum_radii_sweep.analyze_game import analyze_game
from other.pendulum_radii_sweep.utils import visualize

# Utils
from alutils import get_logger, Color
from alutils.plotly import build_plotly_plot
logger = get_logger(__name__)

# Logging
import logging
logging.basicConfig(level=logging.INFO)

# Experiment folder
EXPERIMENT_FOLDER = OUT_FOLDER / "experiment_4"
if not EXPERIMENT_FOLDER.exists():
    EXPERIMENT_FOLDER.mkdir(exist_ok=True)
EXPERIMENT_FOLDER_TEMP = EXPERIMENT_FOLDER / "temp"
if not EXPERIMENT_FOLDER_TEMP.exists():
    EXPERIMENT_FOLDER_TEMP.mkdir(exist_ok=True)

# Frank-Wolfe
FRANK_WOLFE_TIME_HORIZON = 200
SIMULATION_TIME_HORIZON = 200
N_FRANK_WOLFE_ITERATIONS = 50

# Simulation episodes
N_EPISODES = 250
N_ROBUST_EPISODES = 250

# Inital state
initial_state = Normal(np.zeros(4), np.diag([0, 0, np.deg2rad(5)**2, 0]))

# Pendulum with physical disturbances
non_linear_physical = InvertedPendulum.from_yaml(
    filename=CONFIG_PENDULUM / "v_high_w_low.yaml",
)
linear_physical_infinite_horizon = LinearizedInvertedPendulum.from_inverted_pendulum(
    non_linear_physical
)
linear_physical = LinearizedInvertedPendulum.from_inverted_pendulum(
    non_linear_physical
)
linear_physical.change_horizon(FRANK_WOLFE_TIME_HORIZON)

# Pendulum with reference disturbances
non_linear_reference = InvertedPendulum.from_yaml(
    filename=CONFIG_PENDULUM / "v_low_w_high.yaml",
)
linear_reference_infinite_horizon = LinearizedInvertedPendulum.from_inverted_pendulum(
    non_linear_reference
)
linear_reference = LinearizedInvertedPendulum.from_inverted_pendulum(
    non_linear_reference
)
linear_reference.change_horizon(FRANK_WOLFE_TIME_HORIZON)

# LQG controllers
lqg_physical_infinite_horizon = LQGZeroMeanController(
    linear_physical_infinite_horizon, initial_state,
)
lqg_physical = LQGZeroMeanController(
    linear_physical, initial_state,
)
lqg_physical_cost = lqg_physical.analytical_expected_cost(
    linear_physical, initial_state
)

lqg_reference_infinite_horizon = LQGZeroMeanController(
    linear_reference_infinite_horizon, initial_state
)
lqg_reference = LQGZeroMeanController(
    linear_reference, initial_state
)
lqg_reference_cost = lqg_reference.analytical_expected_cost(
    linear_reference, initial_state
)

# Log
if True:

    # Compute expected costs again using (U, q) method, i.e., "batch via affine"
    lqg_physical_cost_recomputed = lqg_physical.analytical_expected_cost(
        linear_physical, initial_state, mode="batch_via_affine"
    )
    lqg_reference_cost_recomputed = lqg_reference.analytical_expected_cost(
        linear_reference, initial_state, mode="batch_via_affine"
    )

    logger.info(
        f"LQG controller with physical disturbances:\n"
        f"  - expected cost: {lqg_physical_cost:.4e},\n"
        f"  - expected cost via (U, q): {lqg_physical_cost_recomputed:.4e}."
    )
    logger.info(
        f"LQG controller with reference disturbances:\n"
        f"  - expected cost: {lqg_reference_cost:.4e},\n"
        f"  - expected cost via (U, q): {lqg_reference_cost_recomputed:.4e}."
    )

    logger.info(
        f"Wasserstein distance between physical and reference disturbances:\n"
        f"  - distance_v={Normal.wasserstein_distance(linear_physical.v, linear_reference.v)},\n"
        f"  - distance_w={Normal.wasserstein_distance(linear_physical.w, linear_reference.w)}."
    )

xvw_reference = StationaryZeroMeanNormalDisturbancesXVW(
    x_cov=initial_state.cov,
    v=linear_reference.v,
    w=linear_reference.w,
    T=FRANK_WOLFE_TIME_HORIZON,
)


#r_v_bounds = np.array([0.062])
#r_w_bounds = np.array([0.11])
r_v_bounds = np.array([1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 0.01, 0.03, 0.06, 0.09, 0.12, 0.15, 0.2, 0.5, 0.8, 1.5])
r_w_bounds = np.array([1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 0.01, 0.05, 0.08, 0.11, 0.13, 0.18, 0.2, 0.4, 0.8, 1.5, 2.3])
#r_w_bounds = np.full_like(r_v_bounds, 0.11)  # Use a constant w bound for all v bounds

#r_w_bounds = np.array([1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 0.01, 0.05, 0.08, 0.11, 0.3, 0.5, 0.9, 1.5, 3]) #, 0.13, 0.18, 0.2, 0.4, 0.8, 1.5, 2.3])
#r_v_bounds = np.full_like(r_w_bounds, 0.062)  # Use a constant v bound for all w bounds
#r_v_bounds = np.full_like(r_w_bounds, 1e-5)  # Use a constant v bound for all w bounds

assert len(r_v_bounds) == len(r_w_bounds)
#r_w_bounds = np.array([0.11])
N = len(r_v_bounds)
#N_w = len(r_w_bounds)

N_v = N
worst_case_disturbances_list: list[StationaryZeroMeanNormalDisturbancesXVW] = []
episodes_list: list[Episodes] = []
worst_case_cost_list: list[float] = []

for n_v in range(N_v):

    # Parameters
    r_v_bound = r_v_bounds[n_v]
    r_w_bound = r_w_bounds[n_v]  # Use corresponding w bound

    # Build DRGame
    game = DRLinearStationaryZeroMeanGaussianGame(
        linear_reference, # disturbances are irrelevant here
        xvw_reference=xvw_reference,
        r_x_bound=0,
        r_v_bound=r_v_bound,
        r_w_bound=r_w_bound,
    )

    # Analyze game
    worst_case_disturbances, robust_policy, episodes, worst_case_cost = \
        analyze_game(
            game=game,
            physical_system=non_linear_physical,
            folder=EXPERIMENT_FOLDER_TEMP,
            physical_initial_state=initial_state,
            n_frank_wolfe_iterations=N_FRANK_WOLFE_ITERATIONS,
            n_episodes=N_ROBUST_EPISODES,
            extend_controller_to_infinite_horizon=False,
            extended_time_horizon=SIMULATION_TIME_HORIZON,
            extended_infinite_horizon_linear_system=linear_reference_infinite_horizon,
        )

    # Save results
    worst_case_disturbances_list.append(worst_case_disturbances)
    episodes_list.append(episodes)
    worst_case_cost_list.append(worst_case_cost)

    # Log
    logger.info(
        f"Game with r_v={r_v_bound:.2f}, r_w={r_w_bound:.2f}:\n"
        f"  - average simulation cost: {episodes.average_total_cost},\n"
        f"    (non-linear system, physical disturbances, extended time horizon)\n"
        f"  - worst-case linear cost : {worst_case_cost},\n"
        f"    (linear system, worst-case disturbances, short Frank-Wolfe time horizon)\n"
    )

# Minimum balancing time to be considered as a successful balance
T_success= int(SIMULATION_TIME_HORIZON * 0.8)     # in number of timesteps
time_success = T_success * non_linear_physical.dt # in seconds

# Plot experiment
balancing_times_robust = np.zeros((N, N_ROBUST_EPISODES))
balancing_success_robust = np.zeros(N)
#costs = np.array([episodes_list[n_v][n_w].total_costs for n_v in range(N_v)])
costs = np.zeros((N, N_ROBUST_EPISODES))
for n_v in range(N_v):
        episodes = episodes_list[n_v]

        balancing_time, balancing_mask, avg_cost_per_second_balancing = \
            non_linear_physical.compute_balancing_metrics(episodes)

        costs[n_v, :] = avg_cost_per_second_balancing # (N_ROBUST_EPISODES,)
        balancing_times_robust[n_v, :] = balancing_time
        balancing_success_robust[n_v] = np.mean(balancing_time >= time_success)

        # Plot theta trace for "average" n_v (TODO)
        if n_v == N//2:
            trace_robust_thetas = non_linear_physical.plot_theta_episodes_traces(
                episodes,
                color=COLOR_ROBUST,
            )

def scatter_percentile(
        x: NDArray,
        values: NDArray,
        name: str,
        mean_color: Color,
        percentile_color: Color,
        mode: str = "lines"
    ) -> list[go.Scatter]:
    """
    Args:
        x (NDArray(N,)): X-axis values.
        values (NDArray(N, S)): Values to plot.
    """
    # Validate inputs
    if not isinstance(x, np.ndarray) or not x.ndim == 1:
        raise ValueError("The argument `x` must be a 1D NumPy array.")
    if not isinstance(values, np.ndarray) or not values.ndim == 2:
        raise ValueError("The argument `values` must be a 2D NumPy array.")
    if not values.shape[0] == x.shape[0]:
        raise ValueError(
            "The dimensions of `x` and `values` must be `(N,)` and `(N, S)`, "
            "respectively."
        )
    if not mean_color.has_alpha:
        mean_color = mean_color.with_opacity(1.)
    if not percentile_color.has_alpha:
        percentile_color = percentile_color.with_opacity(0.3)

    # Compute mean and standard deviation
    mean = values.mean(axis=-1)
    percentile_25 = np.percentile(values, 25, axis=-1)
    percentile_75 = np.percentile(values, 75, axis=-1)

    # Build mean and std scatter traces
    mean_scatter = go.Scatter(
        x=x,
        y=mean,
        mode=mode,
        line=dict(color=mean_color.rgba_string(), width=2),
        name=name,
    )
    percentile_scatter = go.Scatter(
        x=np.concatenate([
            x, x[::-1]
        ]),
        y=np.concatenate([
            percentile_75, percentile_25[::-1]
        ]),
        fill='toself',
        fillcolor=percentile_color.rgba_string(),
        line=dict(color=Color().rgba_string(0.)),
        hoverinfo="skip",
    )
    return [mean_scatter, percentile_scatter]


# Robust LQG
traces_robust_cost_wrt_r_v = scatter_percentile(
    x=r_v_bounds,
    values=costs,
    name='Robust LQG',
    mean_color=COLOR_ROBUST,
    percentile_color=COLOR_ROBUST,
    mode="lines+markers",
)
traces_robust_cost_wrt_r_w = scatter_percentile(
    x=r_w_bounds,
    values=costs,
    name='Robust LQG',
    mean_color=COLOR_ROBUST,
    percentile_color=COLOR_ROBUST,
    mode="lines+markers",
)

traces_robust_balancing_wrt_r_v = scatter_percentile(
    x=r_v_bounds,
    values=balancing_times_robust,
    name='Robust LQG',
    mean_color=COLOR_ROBUST,
    percentile_color=COLOR_ROBUST,
    mode="lines+markers",
)
traces_robust_balancing_wrt_r_w = scatter_percentile(
    x=r_w_bounds,
    values=balancing_times_robust,
    name='Robust LQG',
    mean_color=COLOR_ROBUST,
    percentile_color=COLOR_ROBUST,
    mode="lines+markers",
)

trace_robust_success_wrt_r_v = go.Scatter(
    x=r_v_bounds,
    y=balancing_success_robust,
    mode="lines+markers",
    line=dict(color=COLOR_ROBUST.rgb_string()),
    name='Robust LQG'
)
trace_robust_success_wrt_r_w = go.Scatter(
    x=r_w_bounds,
    y=balancing_success_robust,
    mode="lines+markers",
    line=dict(color=COLOR_ROBUST.rgb_string()),
    name='Robust LQG'
)

trace_worst_case_cost_wrt_r_v = go.Scatter(
    x=r_v_bounds,
    y=worst_case_cost_list,
    mode='lines',
    line=dict(color=COLOR_ROBUST.rgb_string(), width=1, dash="dot"),
    name='Robust LQG - Worst-case cost'
)
trace_worst_case_cost_wrt_r_w = go.Scatter(
    x=r_w_bounds,
    y=worst_case_cost_list,
    mode='lines',
    line=dict(color=COLOR_ROBUST.rgb_string(), width=1, dash="dot"),
    name='Robust LQG - Worst-case cost'
)

# Reference LQG
simulation = Simulation(
    non_linear_physical,
    lqg_reference,
    initial_state,
    SIMULATION_TIME_HORIZON
)
episodes = simulation.run_n_episodes(n_episodes=N_EPISODES)

balancing_time, balancing_mask, avg_cost_per_second_balancing = \
    non_linear_physical.compute_balancing_metrics(episodes)

traces_reference_cost_wrt_r_v = scatter_percentile(
    x=r_v_bounds,
    values=avg_cost_per_second_balancing[None, :][[0]*N, :], # (N, S)
    name='Reference LQG',
    mean_color=COLOR_REFERENCE,
    percentile_color=COLOR_REFERENCE,
)
traces_reference_cost_wrt_r_w = scatter_percentile(
        x=r_w_bounds,
        values=avg_cost_per_second_balancing[None, :][[0]*N, :], # (N, S)
        name='Reference LQG',
        mean_color=COLOR_REFERENCE,
        percentile_color=COLOR_REFERENCE,
    )

traces_reference_balancing_wrt_r_v = scatter_percentile(
    x=r_v_bounds,
    values=balancing_time[None, :][[0]*N, :], # (N, S)
    mean_color=COLOR_REFERENCE,
    percentile_color=COLOR_REFERENCE,
    name='Reference LQG',
    mode='lines',
)
traces_reference_balancing_wrt_r_w = scatter_percentile(
    x=r_w_bounds,
    values=balancing_time[None, :][[0]*N, :], # (N, S)
    mean_color=COLOR_REFERENCE,
    percentile_color=COLOR_REFERENCE,
    name='Reference LQG',
    mode='lines',
)

trace_reference_success_wrt_r_v = go.Scatter(
    x=r_v_bounds,
    y=[np.mean(balancing_time >= time_success)] * N,
    mode="lines",
    line=dict(color=COLOR_REFERENCE.rgb_string()),
    name='Reference LQG',
)
trace_reference_success_wrt_r_w = go.Scatter(
    x=r_w_bounds,
    y=[np.mean(balancing_time >= time_success)] * N,
    mode="lines",
    line=dict(color=COLOR_REFERENCE.rgb_string()),
    name='Reference LQG',
)

trace_reference_thetas = non_linear_physical.plot_theta_episodes_traces(
    episodes,
    color=COLOR_REFERENCE,
)

# Physical LQG
simulation = Simulation(
    non_linear_physical,
    lqg_physical,
    initial_state,
    SIMULATION_TIME_HORIZON
)
episodes = simulation.run_n_episodes(n_episodes=N_EPISODES)

balancing_time, balancing_mask, avg_cost_per_second_balancing = \
    non_linear_physical.compute_balancing_metrics(episodes)

costs = avg_cost_per_second_balancing[None, :][[0]*N_v, :]  # (N_v, S)

traces_physical_cost_wrt_r_v = scatter_percentile(
    x=r_v_bounds,
    values=costs,
    name='Physical LQG',
    mean_color=COLOR_PHYSICAL,
    percentile_color=COLOR_PHYSICAL,
)
traces_physical_cost_wrt_r_w = scatter_percentile(
        x=r_w_bounds,
        values=costs,
        name='Physical LQG',
        mean_color=COLOR_PHYSICAL,
        percentile_color=COLOR_PHYSICAL,
    )

traces_physical_balancing_wrt_r_v = scatter_percentile(
    x=r_v_bounds,
    values=balancing_time[None, :][[0]*N, :],
    mean_color=COLOR_PHYSICAL,
    percentile_color=COLOR_PHYSICAL,
    name='Physical LQG',
    mode='lines',
)
traces_physical_balancing_wrt_r_w = scatter_percentile(
    x=r_w_bounds,
    values=balancing_time[None, :][[0]*N, :],
    mean_color=COLOR_PHYSICAL,
    percentile_color=COLOR_PHYSICAL,
    name='Physical LQG',
    mode='lines',
)

trace_physical_success_wrt_r_v = go.Scatter(
    x=r_v_bounds,
    y=[np.mean(balancing_time >= time_success)] * N,
    mode="lines",
    line=dict(color=COLOR_PHYSICAL.rgb_string()),
    name='Physical LQG',
)
trace_physical_success_wrt_r_w = go.Scatter(
    x=r_w_bounds,
    y=[np.mean(balancing_time >= time_success)] * N,
    mode="lines",
    line=dict(color=COLOR_PHYSICAL.rgb_string()),
    name='Physical LQG',
)

trace_physical_thetas = non_linear_physical.plot_theta_episodes_traces(
    episodes,
    color=COLOR_PHYSICAL,
)

# Balancing time bounds
trace_balancing_bound_wrt_r_v = go.Scatter(
    x=r_v_bounds,
    y=np.full_like(r_v_bounds, SIMULATION_TIME_HORIZON * non_linear_physical.dt),
    mode='lines',
    line=dict(color="lightgray", width=1, dash="dash"),
    name='Time horizon',
)
trace_balancing_bound_wrt_r_w = go.Scatter(
    x=r_w_bounds,
    y=np.full_like(r_w_bounds, SIMULATION_TIME_HORIZON * non_linear_physical.dt),
    mode='lines',
    line=dict(color="lightgray", width=1, dash="dash"),
    name='Time horizon',
)

# Disturbances plot
disturbances_plot = visualize(
    process_disturbances=[
        {
            "normal": linear_reference.v,
            "name": "Reference process disturbance v",
            "line_style": {"color": COLOR_REFERENCE.rgb_string()},
            "hovertemplate": "Reference<extra></extra>",
        },
        {
            "normal": linear_physical.v,
            "name": "Physical process disturbance v",
            "line_style": {"color": COLOR_PHYSICAL.rgb_string()},
            "hovertemplate": "Physical<extra></extra>",
        },
    ] + [
        {
            "normal": worst_case_disturbances_list[n_v].v,
            "name": f"r_v={r_v_bounds[n_v]:.1e}, r_w={r_w_bounds[n_v]:.1e}",
            "line_style": {"color": COLOR_ROBUST.rgba_string(0.5)},
            "hovertemplate": f"r_v={r_v_bounds[n_v]:.1e}, r_w={r_w_bounds[n_v]:.1e} <extra>worst-case</extra>",
        }
        for n_v in range(N_v)
    ],
    measurement_disturbances=[
        {
            "normal": linear_reference.w,
            "name": "Reference measurement disturbance w",
            "line_style": {"color": COLOR_REFERENCE.rgb_string()},
            "hovertemplate": "Reference<extra></extra>",
        },
        {
            "normal": linear_physical.w,
            "name": "Physical measurement disturbance w",
            "line_style": {"color": COLOR_PHYSICAL.rgb_string()},
            "hovertemplate": "Physical<extra></extra>",
        },
    ] + [
        {
            "normal": worst_case_disturbances_list[n_v].w,
            "name": f"r_v={r_v_bounds[n_v]:.1e}, r_w={r_w_bounds[n_v]:.1e}",
            "line_style": {"color": COLOR_ROBUST.rgba_string(0.5)},
            "hovertemplate": f"r_v={r_v_bounds[n_v]:.1e}, r_w={r_w_bounds[n_v]:.1e} <extra>worst-case</extra>",
        }
        for n_v in range(N_v)
    ]
)

# Plot
plot = [
    [
        {
            "title": r"$\text{Cost performance w.r.t. } r_v$",
            "traces": traces_robust_cost_wrt_r_v + \
                      traces_reference_cost_wrt_r_v + \
                      traces_physical_cost_wrt_r_v + \
                      [trace_worst_case_cost_wrt_r_v],
            "xlabel": r"$r_v$",
            "ylabel": r"$\text{Cost per second}$",
            "log_scale_x": True,
            "shared_x_axis_identifier": "r_v",
            "ylim": [0, 1e3],
        },
        {
            "title": r"$\text{Cost performance w.r.t. } r_w$",
            "traces": traces_robust_cost_wrt_r_w + \
                      traces_reference_cost_wrt_r_w + \
                      traces_physical_cost_wrt_r_w + \
                      [trace_worst_case_cost_wrt_r_w],
            "xlabel": r"$r_w$",
            "ylabel": r"$\text{Cost per second}$",
            "log_scale_x": True,
            "shared_x_axis_identifier": "r_w",
            "ylim": [0, 1e3],
        },
    ],
    [
        {
            "title": r"$\text{Balancing time w.r.t. } r_v$",
            "traces": traces_robust_balancing_wrt_r_v + \
                      traces_reference_balancing_wrt_r_v + \
                      traces_physical_balancing_wrt_r_v + \
                      [trace_balancing_bound_wrt_r_v],
            "xlabel": r"$r_v$",
            "ylabel": r"$\text{Balancing time}$",
            "log_scale_x": True,
            #"ylim": [0, episodes.T * non_linear_physical.dt * 1.1],
            "shared_x_axis_identifier": "r_v",
        },
        {
            "title": r"$\text{Balancing time w.r.t. } r_w$",
            "traces": traces_robust_balancing_wrt_r_w + \
                      traces_reference_balancing_wrt_r_w + \
                      traces_physical_balancing_wrt_r_w + \
                      [trace_balancing_bound_wrt_r_w],
            "xlabel": r"$r_w$",
            "ylabel": r"$\text{Balancing time}$",
            "log_scale_x": True,
            #"ylim": [0, episodes.T * non_linear_physical.dt * 1.1],
            "shared_x_axis_identifier": "r_w",
        }
    ],
    [
        {
            "title": r"$\text{Balancing succes after } " + f"{time_success:.2f}" + r"s \text{ w.r.t. } r_v$",
            "traces": [trace_robust_success_wrt_r_v,
                       trace_reference_success_wrt_r_v,
                       trace_physical_success_wrt_r_v],
            "xlabel": r"$r_v$",
            "ylabel": r"$\text{Balancing succes}$",
            "ylim": [0, 1.1],
            "shared_x_axis_identifier": "r_v",
            "tick_format_y": ".0%",

        },
        {
            "title": r"$\text{Balancing succes after } " + f"{time_success:.2f}" + r"s \text{ w.r.t. } r_w$",
            "traces": [trace_robust_success_wrt_r_w,
                       trace_reference_success_wrt_r_w,
                       trace_physical_success_wrt_r_w],
            "xlabel": r"$r_w$",
            "ylabel": r"$\text{Balancing succes}$",
            "ylim": [0, 1.1],
            "shared_x_axis_identifier": "r_w",
            "tick_format_y": ".0%",
        },
    ],
    [
        {
            "title": r"$\text{Corresponding } r_w \text{ radius}$",
            "traces": [
                go.Scatter(
                    x=r_v_bounds,
                    y=r_w_bounds,
                    mode='lines+markers',
                    line=dict(color=Color("#000000").rgb_string(), width=2),
                    name=r"r_w",
                ),
            ],
            "xlabel": r"$r_v$",
            "log_scale_x": True,
            "ylabel": r"$r_w$",
            "shared_x_axis_identifier": "r_v",
        },
        {
            "title": r"$\text{Corresponding } r_v \text{ radius}$",
            "traces": [
                go.Scatter(
                    x=r_w_bounds,
                    y=r_v_bounds,
                    mode='lines+markers',
                    line=dict(color=Color("#000000").rgb_string(), width=2),
                    name=r"r_v",
                ),
            ],
            "xlabel": r"$r_w$",
            "log_scale_x": True,
            "ylabel": r"$r_v$",
            "shared_x_axis_identifier": "r_w",
        }
    ]
] + disturbances_plot + [ # ugly code, TODO
    [
        {
            "title": "Pendulum angle for physical LQG",
            "traces": trace_physical_thetas,
            "xlabel": r"$\text{time } t \text{ [s]}$",
            "ylabel": r"$\theta \text{ [°]}$",
            "xlim": [0, episodes.T * non_linear_physical.dt],
            "ylim": [-95, 95],
            "shared_x_axis_identifier": "time",
        },
        None
    ],
    [
        {
            "title": "Pendulum angle for reference LQG",
            "traces": trace_reference_thetas,
            "xlabel": r"$\text{time } t \text{ [s]}$",
            "ylabel": r"$\theta \text{ [°]}$",
            "xlim": [0, episodes.T * non_linear_physical.dt],
            "ylim": [-95, 95],
            "shared_x_axis_identifier": "time",
        },
        None
    ],
    [
        {
            "title": r"$\text{Pendulum angle for robust LQG for } r_v = " + f"{r_v_bounds[N//2]:.1e}$",
            "traces": trace_robust_thetas,
            "xlabel": r"$\text{time } t \text{ [s]}$",
            "ylabel": r"$\theta \text{ [°]}$",
            "xlim": [0, episodes.T * non_linear_physical.dt],
            "ylim": [-95, 95],
            "shared_x_axis_identifier": "time",
        },
        None
    ]
]

build_plotly_plot(
    plot=plot,
    title='Robust Control Performance',
    output_html=EXPERIMENT_FOLDER / "robust_control_performance.html",
    open_browser=False,
    hover_mode="closest",
)
