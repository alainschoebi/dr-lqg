# Typing
from typing import Dict, Iterable, cast

# NumPy
import numpy as np
from numpy.typing import NDArray

# Python
from pathlib import Path
from tqdm import tqdm
import argparse
import re

# YAML
from ruamel.yaml import YAML

# Plotly
import plotly.graph_objects as go

# DR-LQG
from drlqg.distributions import Normal
from drlqg.simulation import Episodes
from drlqg.disturbances import StationaryZeroMeanNormalDisturbancesXVW
from drlqg.utils import OUT_FOLDER
from drlqg.visualization import COLOR_PHYSICAL, COLOR_REFERENCE, COLOR_ROBUST,\
    COLOR_INITIAL_STATE

# DR-LQG Pendulum
from drlqg.examples.pendulum.config import CONFIG_PENDULUM
from drlqg.examples.pendulum.inverted_pendulum import InvertedPendulum
from drlqg.examples.pendulum.utils import plot_pendulum_process_disturbance, \
    plot_pendulum_measurement_disturbance

# Utils
from alutils import Color, get_logger, RuntimeUnreachableError
from alutils.plotly import build_plotly_plot
logger = get_logger(__name__, log_file=OUT_FOLDER.parent / "log" / "loop.log")

# Logging
import logging
logging.basicConfig(level=logging.DEBUG)
logger.setLevel(logging.DEBUG)

# Folders
REF_FOLDER = CONFIG_PENDULUM / "reference"

# Argument parser
parser = argparse.ArgumentParser(
    description="Analysis of Robust Pendulum Experiments with Random Parameters"
)
parser.add_argument(
    "-i", "--input_folder", type=str,
    default=str(OUT_FOLDER / "robust_pendulum_parameters"),
    help="Input folder containing the experiments"
)
parser.add_argument(
    "-o", "--output_folder", type=str,
    default=str(OUT_FOLDER),
    help="Output folder for saving results"
)
parser.add_argument(
    "--visualize_disturbances_only", action="store_true",
    help="Only visualize disturbances without looking at the simulations"
)
parser.add_argument(
    "--max_n_disturbances_visualized", type=int, default=50,
    help="Maximum number of disturbances to visualize (default: 50)"
)
parser.add_argument(
    "--max_n_episodes_to_load", type=int, default=-1,
    help="Maximum number of episodes to load (default: -1, meaning no limit)"
)
args = parser.parse_args()

# Parse arguments
EXPERIMENT_FOLDER = Path(args.input_folder)
SAVE_FOLDER = Path(args.output_folder)
VISUALIZE_DISTURBANCES_ONLY = args.visualize_disturbances_only

# Look for experiments within the folder
pattern = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}-\d{3}")
experiments = [d for d in EXPERIMENT_FOLDER.iterdir() if d.is_dir()]
experiments = [d for d in experiments if pattern.match(d.name)]
experiments = sorted(set(experiments), key=lambda x: x.name)

# Limit the number of experiments to load
if not args.max_n_episodes_to_load == -1:
    experiments = experiments[:min(args.max_n_episodes_to_load, len(experiments))]

if len(experiments) == 0:
    logger.error(f"No experiments found in `{EXPERIMENT_FOLDER}`. Exiting.")
    exit(1)
logger.info(f"Found {len(experiments)} experiment(s) in `{EXPERIMENT_FOLDER}`.")

# Load experiments
timestamp_s: list[str] = []
balancing_time_s_physical = []
balancing_time_s_reference = []
balancing_time_s_robust = []
avg_cost_per_second_balancing_s_physical = []
avg_cost_per_second_balancing_s_reference = []
avg_cost_per_second_balancing_s_robust = []
r_v_bound_s, r_w_bound_s = [], []
xvw_physical_s = []
xvw_reference_s = []
xvw_robust_s = []

T: int | None = None
dt: float | None = None
N_EPISODES: int | None = None
N_FW_ITERATIONS: int | None = None

def append_episodes_metrics(
        episodes: Episodes, dt: float,
        balancing_time_s: list[NDArray],
        avg_cost_per_second_balancing_s: list[NDArray],
    ):

    balancing_time, _, avg_cost_per_second_balancing = \
        InvertedPendulum.balancing_metrics(episodes, dt)

    balancing_time_s.append(balancing_time)
    avg_cost_per_second_balancing_s.append(avg_cost_per_second_balancing)

def analyze_experiment(
        params: Dict,
        pendulum: InvertedPendulum,
        xvw_physical: StationaryZeroMeanNormalDisturbancesXVW,
        xvw_reference: StationaryZeroMeanNormalDisturbancesXVW,
        xvw_robust: StationaryZeroMeanNormalDisturbancesXVW | None,
        ep_physical: Episodes | None,
        ep_reference: Episodes | None,
        ep_robust: Episodes | None,
    ) -> None:

    # Use global variables
    global VISUALIZE_DISTURBANCES_ONLY
    global T, dt, N_EPISODES, N_FW_ITERATIONS

    # If first experiment
    if T is None or dt is None:
        T = params["parameters"]["time_horizon"]
        dt = pendulum.dt
        N_EPISODES = params["parameters"]["n_episodes"]
        N_FW_ITERATIONS = params["parameters"]["n_frank_wolfe_iterations"]

    # Record timestamp
    timestamp = params["metadata"]["timestamp"]
    timestamp_s.append(timestamp)

    # Verify consistency between experiments
    # Time horizon (error)
    T_i = params["parameters"]["time_horizon"]
    if not T == T_i:
        logger.error(
            f"Inconsistent time horizons found. Time horizons {T} vs "
            f"{T_i} in experiments {timestamp_s[0]} and {timestamp_s[-1]}. "
            f"Exiting."
        )
        exit(1)

    # Timestep dt (error)
    if not dt == pendulum.dt:
        logger.error(
            f"Inconsistent timestep durations found. Timestep {dt} vs "
            f"{pendulum.dt} in experiments {timestamp_s[0]} and "
            f"{timestamp_s[-1]}. Exiting."
        )
        exit(1)

    # Number of simulation episodes (warning)
    n_episodes = params["parameters"]["n_episodes"]
    if not N_EPISODES == n_episodes:
        logger.warning(
            f"Inconsistent number of episodes found. Number of episodes "
            f"{N_EPISODES} vs {n_episodes} in experiments "
            f"{timestamp_s[0]} and {timestamp_s[-1]}. Continuing."
        )

    # Number of Frank-Wolfe iterations (warning)
    n_fw_iterations = params["parameters"]["n_frank_wolfe_iterations"]
    if not N_FW_ITERATIONS == n_fw_iterations:
        logger.warning(
            f"Inconsistent number of Frank-Wolfe iterations found. "
            f"Number of iterations {N_FW_ITERATIONS} vs "
            f"{n_fw_iterations} in experiments {timestamp_s[0]} and "
            f"{timestamp_s[-1]}. Continuing."
        )

    # Visualize disturbances only flag
    if not VISUALIZE_DISTURBANCES_ONLY:
        if any(ep is None for ep in [ep_physical, ep_reference, ep_robust]):
            raise ValueError(
                "When `VISUALIZE_DISTURBANCES_ONLY` is False, the simulation "
                "episodes `ep_physical`, `ep_reference` and `ep_robust` must "
                "all be provided."
            )
        if xvw_robust is None:
            raise ValueError(
                "When `VISUALIZE_DISTURBANCES_ONLY` is False, the robust "
                "(worst-case) disturbances XVW `xvw_robust` must be provided."
            )

    # Compute and append episodes metrics
    if not VISUALIZE_DISTURBANCES_ONLY:
        append_episodes_metrics(
            cast(Episodes, ep_physical), dt,
            balancing_time_s_physical,
            avg_cost_per_second_balancing_s_physical
        )
        append_episodes_metrics(
            cast(Episodes, ep_reference), dt,
            balancing_time_s_reference,
            avg_cost_per_second_balancing_s_reference
        )
        append_episodes_metrics(
            cast(Episodes, ep_robust), dt,
            balancing_time_s_robust,
            avg_cost_per_second_balancing_s_robust
        )

    # Append ambiguity radii
    r_v_bound_s.append(params["radii"]["r_v_bound"])
    r_w_bound_s.append(params["radii"]["r_w_bound"])

    # Append disturbances XVW
    xvw_physical_s.append(xvw_physical)
    xvw_reference_s.append(xvw_reference)
    if not VISUALIZE_DISTURBANCES_ONLY: xvw_robust_s.append(xvw_robust)


for exp in tqdm(experiments, total=len(experiments),
                desc="Loading experiments", unit="exp"):
    logger.debug(f"Loading experiment with timestamp {exp}.")

    try:
        # Parameters
        yaml = YAML()
        with open(exp / "params.yaml", "r") as f:
            params = yaml.load(f)

        # Physical pendulum
        pendulum = InvertedPendulum.from_yaml(
            exp / "physical_pendulum.yaml"
        )

        # Disturbances XVW
        xvw_physical = StationaryZeroMeanNormalDisturbancesXVW.from_npz(
            exp / "xvw_physical.npz"
        )
        xvw_reference = StationaryZeroMeanNormalDisturbancesXVW.from_npz(
            exp / "xvw_reference.npz"
        )
        xvw_robust = None
        if not VISUALIZE_DISTURBANCES_ONLY:
            xvw_robust = StationaryZeroMeanNormalDisturbancesXVW.from_npz(
                exp / "xvw_worst.npz"
            )

        # Simulation episodes
        ep_physical, ep_reference, ep_robust = None, None, None
        if not VISUALIZE_DISTURBANCES_ONLY:
            ep_physical = Episodes.from_npz(exp / "episodes_physical.npz")
            ep_reference = Episodes.from_npz(exp / "episodes_reference.npz")
            ep_robust = Episodes.from_npz(exp / "episodes_robust.npz")

    except Exception as e:
        logger.warning(
            f"Failed to load experiment with timestamp {exp.name}. "
            f"Skipping it. Error: {e}"
        )
        continue

    # Timestamp
    if not params["metadata"]["timestamp"] == exp.name:
        logger.error(
            f"Inconsistent timestamps found between folder {exp.name} "
            f"and parameters metadata {params['metadata']['timestamp']}. "
            f"Exiting."
        )
        exit(1)

    analyze_experiment(
        params=params,
        pendulum=pendulum,
        xvw_physical=xvw_physical,
        xvw_reference=xvw_reference,
        xvw_robust=xvw_robust,
        ep_physical=ep_physical,
        ep_reference=ep_reference,
        ep_robust=ep_robust,
    )

# Verify that at least one experiment was loaded
if len(timestamp_s) == 0:
    logger.error("Could not load any valid experiment. Exiting.")
    exit(1)
logger.info(
    f"Successfully loaded {len(timestamp_s)} experiment(s). Skipped "
    f"{len(experiments) - len(timestamp_s)} experiment(s) due to errors."
)

# Type checking
if not isinstance(T, int) or not isinstance(dt, float):
    raise RuntimeUnreachableError()

# Plot layout
plot = []

# Build plots
BALANCING_TIME_THRESHOLD = 0.8 * T * dt
def plot_episodes_metrics(
        balancing_time_s: NDArray,                # (N_exp, N_ep)
        avg_cost_per_second_balancing_s: NDArray, # (N_exp, N_ep)
        name: str,
        color: Color,
    ) -> tuple[go.Histogram, go.Histogram, go.Histogram, go.Histogram,
               go.Scatter, go.Scatter]:

    global T, dt
    if not isinstance(T, int) or not isinstance(dt, float):
        raise RuntimeUnreachableError()

    balancing_time_min_s = np.min(balancing_time_s, axis=-1)   # (N_exp,)
    balancing_time_mean_s = np.mean(balancing_time_s, axis=-1) # (N_exp,)
    balancing_success_s = \
        np.mean(balancing_time_s > BALANCING_TIME_THRESHOLD, axis=-1) # (N_exp,)
    mean_avg_cost_s = np.mean(avg_cost_per_second_balancing_s, axis=-1)#(N_exp,)

    histogram_kwargs = dict(
        histnorm="probability",
        name=name,
        marker=dict(color=color.rgba_string(0.5), line=dict(width=0)),
    )
    time_bin_kwargs = dict(
        xbins=dict(start=0, end=T * dt, size=T * dt / 30 + 1e-6,),
    )

    balancing_time_min_histogram = go.Histogram(
        x=balancing_time_min_s,
        **histogram_kwargs,
        **time_bin_kwargs,
    )

    balancing_time_mean_histogram = go.Histogram(
        x=balancing_time_mean_s,
        **histogram_kwargs,
        **time_bin_kwargs,
    )

    balancing_success_histogram = go.Histogram(
        x=balancing_success_s,
        **histogram_kwargs,
        xbins=dict(start=0, end=1 + 1e-6, size=1/30),
    )

    mean_avg_cost_histogram = go.Histogram(
        x=mean_avg_cost_s,
        **histogram_kwargs,
        xbins=dict(
            start=0,
            end=np.percentile(mean_avg_cost_s, 95),
            size=np.percentile(mean_avg_cost_s, 95) / 30,
        )
    )

    balancing_time_s = np.array(balancing_time_s) # (N_exp, N_ep)
    still_balancing_after_t_seconds_scatter = go.Scatter(
        x=[t * dt for t in range(T)],
        y=[np.mean(balancing_time_s >= t * dt) for t in range(T)],
        mode="lines",
        line=dict(color=color.hex),
        name=name,
    )

    x_flat = np.array(balancing_time_s).flatten()
    y_flat = np.array(avg_cost_per_second_balancing_s).flatten()
    idx = np.random.choice(len(x_flat), size=500, replace=False)
    correlation_scatter = go.Scatter(
        x=x_flat[idx],
        y=y_flat[idx],
        mode="markers",
        marker=dict(color=color.hex, opacity=0.5, size=1),
        name=name,
        hoverinfo="skip",
    )

    return (
        balancing_time_min_histogram, balancing_time_mean_histogram,
        balancing_success_histogram, mean_avg_cost_histogram,
        still_balancing_after_t_seconds_scatter,
        correlation_scatter,
    )


if not VISUALIZE_DISTURBANCES_ONLY:
    (
        balancing_time_min_histogram_physical,
        balancing_time_mean_histogram_physical,
        balancing_success_histogram_physical,
        mean_avg_cost_histogram_physical,
        still_balancing_after_t_seconds_scatter_physical,
        correlation_scatter_physical,
    ) = plot_episodes_metrics(
            np.array(balancing_time_s_physical),
            np.array(avg_cost_per_second_balancing_s_physical),
            "Physical", COLOR_PHYSICAL
        )

    (
        balancing_time_min_histogram_reference,
        balancing_time_mean_histogram_reference,
        balancing_success_histogram_reference,
        mean_avg_cost_histogram_reference,
        still_balancing_after_t_seconds_scatter_reference,
        correlation_scatter_reference,
    ) = plot_episodes_metrics(
            np.array(balancing_time_s_reference),
            np.array(avg_cost_per_second_balancing_s_reference),
            "Reference", COLOR_REFERENCE
        )

    (
        balancing_time_min_histogram_robust,
        balancing_time_mean_histogram_robust,
        balancing_success_histogram_robust,
        mean_avg_cost_histogram_robust,
        still_balancing_after_t_seconds_scatter_robust,
        correlation_scatter_robust,
    ) = plot_episodes_metrics(
            np.array(balancing_time_s_robust),
            np.array(avg_cost_per_second_balancing_s_robust),
            "Robust", COLOR_ROBUST
        )

    # Export
    np.savez(
        SAVE_FOLDER / "metrics.npz",
        balancing_time_s_physical=np.array(balancing_time_s_physical),
        balancing_time_s_reference=np.array(balancing_time_s_reference),
        balancing_time_s_robust=np.array(balancing_time_s_robust),
        avg_cost_per_second_balancing_s_physical=np.array(avg_cost_per_second_balancing_s_physical),
        avg_cost_per_second_balancing_s_reference=np.array(avg_cost_per_second_balancing_s_reference),
        avg_cost_per_second_balancing_s_robust=np.array(avg_cost_per_second_balancing_s_robust),
    )

    # Comparison scatters
    comparison_time_line_scatter = go.Scatter(
        x=[0, dt * T],
        y=[0, dt * T],
        mode="lines",
        line=dict(color="black", dash="dash", width=1),
        hoverinfo="skip",
    )

    COST_BOUND = 50
    comparison_cost_line_scatter = go.Scatter(
        x=[0, COST_BOUND],
        y=[0, COST_BOUND],
        mode="lines",
        line=dict(color="black", dash="dash", width=1),
        hoverinfo="skip",
    )

    reference_vs_physical_time_scatter = go.Scatter(
        x=np.mean(balancing_time_s_reference, axis=-1),
        y=np.mean(balancing_time_s_physical, axis=-1),
        mode="markers",
        marker=dict(color="black", opacity=0.5, size=2),
        hoverinfo="skip",
    )
    reference_vs_robust_time_scatter = go.Scatter(
        x=np.mean(balancing_time_s_reference, axis=-1),
        y=np.mean(balancing_time_s_robust, axis=-1),
        mode="markers",
        marker=dict(color="black", opacity=0.5, size=2),
        hoverinfo="skip",
    )
    physical_vs_robust_time_scatter = go.Scatter(
        x=np.mean(balancing_time_s_physical, axis=-1),
        y=np.mean(balancing_time_s_robust, axis=-1),
        mode="markers",
        marker=dict(color="black", opacity=0.5, size=2),
        hoverinfo="skip",
    )

    reference_vs_physical_cost_scatter = go.Scatter(
        x=np.mean(avg_cost_per_second_balancing_s_reference, axis=-1),
        y=np.mean(avg_cost_per_second_balancing_s_physical, axis=-1),
        mode="markers",
        marker=dict(color="black", opacity=0.5, size=2),
        hoverinfo="skip",
    )
    reference_vs_robust_cost_scatter = go.Scatter(
        x=np.mean(avg_cost_per_second_balancing_s_reference, axis=-1),
        y=np.mean(avg_cost_per_second_balancing_s_robust, axis=-1),
        mode="markers",
        marker=dict(color="black", opacity=0.5, size=2),
        hoverinfo="skip",
    )
    physical_vs_robust_cost_scatter = go.Scatter(
        x=np.mean(avg_cost_per_second_balancing_s_physical, axis=-1),
        y=np.mean(avg_cost_per_second_balancing_s_robust, axis=-1),
        mode="markers",
        marker=dict(color="black", opacity=0.5, size=2),
        hoverinfo="skip",
    )

    time_x_axis_kwargs = {
        "xlim": [0, T * dt],
        "xlabel": r"$\text{time } t \text{ [s]}$",
    }

    plot += [
        [
            {
                "title": "Balancing Time (Min)",
                "traces": [
                    balancing_time_min_histogram_physical,
                    balancing_time_min_histogram_reference,
                    balancing_time_min_histogram_robust,
                ],
                **time_x_axis_kwargs,
            },
            {
                "title": "Balancing Time (Mean)",
                "traces": [
                    balancing_time_mean_histogram_physical,
                    balancing_time_mean_histogram_reference,
                    balancing_time_mean_histogram_robust,
                ],
                **time_x_axis_kwargs,
            },
            {
                "title": f"Balancing Success (after {BALANCING_TIME_THRESHOLD} seconds)",
                "traces": [
                    balancing_success_histogram_physical,
                    balancing_success_histogram_reference,
                    balancing_success_histogram_robust,
                ],
                "xlim": [-0.1, 1.1],
                "tick_format_x": ".0%",
                "xlabel": r"$\text{success percentage [%]}$",
            },
            {
                "title": "Mean Average Cost",
                "traces": [
                    mean_avg_cost_histogram_physical,
                    mean_avg_cost_histogram_reference,
                    mean_avg_cost_histogram_robust,
                ],
                "xlabel": r"$\text{cost (mean over simulations runs) (average per second balancing)}$",
            }
        ]
    ]

    plot += [
        [
            {
                "title": "Still balancing after t seconds",
                "traces": [
                    still_balancing_after_t_seconds_scatter_physical,
                    still_balancing_after_t_seconds_scatter_reference,
                    still_balancing_after_t_seconds_scatter_robust,
                ],
                **time_x_axis_kwargs,
            },
            {
                "title": "Correlation ?",
                "traces": correlation_scatter_physical,
                "xlabel": "balancing time [s]",
                "ylabel": "avg cost per second balancing"
            },
            {
                "title": "Correlation ?",
                "traces": correlation_scatter_reference,
                "xlabel": "balancing time [s]",
                "ylabel": "avg cost per second balancing"
            },
            {
                "title": "Correlation ?",
                "traces": correlation_scatter_robust,
                "xlabel": "balancing time [s]",
                "ylabel": "avg cost per second balancing"
            },
        ]
    ]

    plot += [
        [
            {
                "title": "Reference vs. physical balancing time",
                "traces": [
                    reference_vs_physical_time_scatter,
                    comparison_time_line_scatter,
                ],
                "xlabel": r"$\text{balancing time } t \text{ [s] with reference controller}$",
                "ylabel": r"$\text{balancing time } t \text{ [s] with phyisical controller}$",
                "xlim": [0, T * dt],
                "ylim": [0, T * dt],
                "equal_aspect_ratio": True,
            },
            {
                "title": "Reference vs. robust balancing time",
                "traces": [
                    reference_vs_robust_time_scatter,
                    comparison_time_line_scatter,
                ],
                "xlabel": r"$\text{balancing time } t \text{ [s] with reference controller}$",
                "ylabel": r"$\text{balancing time } t \text{ [s] with robust controller}$",
                "xlim": [0, T * dt],
                "ylim": [0, T * dt],
                "equal_aspect_ratio": True,
            },
            {
                "title": "Physical vs. robust balancing time",
                "traces": [
                    physical_vs_robust_time_scatter,
                    comparison_time_line_scatter,
                ],
                "xlabel": r"$\text{balancing time } t \text{ [s] with physical controller}$",
                "ylabel": r"$\text{balancing time } t \text{ [s] with robust controller}$",
                "xlim": [0, T * dt],
                "ylim": [0, T * dt],
                "equal_aspect_ratio": True,
            },
            None,
        ],
        [
             {
                "title": "Reference vs. physical cost",
                "traces": [
                    reference_vs_physical_cost_scatter,
                    comparison_cost_line_scatter,
                ],
                "xlabel": r"$\text{avg cost with reference controller}$",
                "ylabel": r"$\text{avg cost with phyiscal controller}$",
                "xlim": [0, COST_BOUND],
                "ylim": [0, COST_BOUND],
                "equal_aspect_ratio": True,
            },
            {
                "title": "Reference vs. robust cost",
                "traces": [
                    reference_vs_robust_cost_scatter,
                    comparison_cost_line_scatter,
                ],
                "xlabel": r"$\text{avg cost with reference controller}$",
                "ylabel": r"$\text{avg cost with robust controller}$",
                "xlim": [0, COST_BOUND],
                "ylim": [0, COST_BOUND],
                "equal_aspect_ratio": True,
            },
            {
                "title": "Physical vs. robust cost",
                "traces": [
                    physical_vs_robust_cost_scatter,
                    comparison_cost_line_scatter,
                ],
                "xlabel": r"$\text{avg cost with physical controller}$",
                "ylabel": r"$\text{avg cost with robust controller}$",
                "xlim": [0, COST_BOUND],
                "ylim": [0, COST_BOUND],
                "equal_aspect_ratio": True,
            },
            None,
        ]
    ]

# Ambiguity radii
radii_trace = go.Scatter(
    x=np.array(r_v_bound_s, dtype=float).tolist(),
    y=np.array(r_w_bound_s, dtype=float).tolist(),
    mode="markers",
    marker=dict(color="black"),
    name="Radii",
    text=[f"Experiment {i}" for i in range(len(r_v_bound_s))],
    hovertemplate="%{text}<extra>r_v=%{x}, r_w=%{y}</extra>"
)

# Process and measurement disturbances
def plot_process_disturbances(
        v_s: list[Normal],
        name: str,
        color: Color,
    ) -> tuple[
        list[go.Scatter], list[go.Scatter], list[go.Scatter],
    ]:

    # Process disturbance v
    process_x_theta_s: list[go.Scatter] = []
    process_x_xdot_s: list[go.Scatter] = []
    process_theta_thetadot_s: list[go.Scatter] = []

    # Limit the number of disturbances visualized
    v_s = v_s[:args.max_n_disturbances_visualized]

    for i, v in enumerate(v_s):

        x_theta, x_xdot, theta_thetadot = plot_pendulum_process_disturbance(
            v,
            f"{name} {i}",
            dict(color=color.hex, width=2),
            fill=color.with_opacity(min(0.5, 5/len(v_s))),
            kwargs = dict(
                hovertemplate=f"Experiment {i} <extra>{name}</extra>",
            ),
        )
        process_x_theta_s.extend(x_theta)
        process_x_xdot_s.extend(x_xdot)
        process_theta_thetadot_s.extend(theta_thetadot)

    return (
        process_x_theta_s, process_x_xdot_s, process_theta_thetadot_s,
    )

def plot_disturbances(
        xvw_s: list[StationaryZeroMeanNormalDisturbancesXVW],
        name: str,
        color: Color,
    ) -> tuple[
        list[go.Scatter], list[go.Scatter], list[go.Scatter], list[go.Scatter]
    ]:

    # Process disturbance v
    process_x_theta_s: list[go.Scatter] = []
    process_x_xdot_s: list[go.Scatter] = []
    process_theta_thetadot_s: list[go.Scatter] = []

    process_x_theta_s, process_x_xdot_s, process_theta_thetadot_s = \
        plot_process_disturbances([xvw.v for xvw in xvw_s], name, color)

    # Measurement disturbance w
    measurement_s: list[go.Scatter] = []


    # Limit the number of disturbances visualized
    xvw_s = xvw_s[:args.max_n_disturbances_visualized]

    for i, xvw in enumerate(xvw_s):

        w = plot_pendulum_measurement_disturbance(
            xvw.w,
            f"{name} {i}",
            dict(color=color.hex, width=2),
            fill=color.with_opacity(min(0.5, 5/len(xvw_s))),
            kwargs = dict(
                hovertemplate=f"Experiment {i} <extra>{name}</extra>",
            ),
        )
        measurement_s.extend(w)

    return (
        process_x_theta_s, process_x_xdot_s, process_theta_thetadot_s,
        measurement_s,
    )

initial_state_x_theta_s, initial_state_x_xdot_s, \
initial_state_theta_thetadot_s = plot_process_disturbances(
    [xvw.x for xvw in xvw_physical_s], "Initial State", COLOR_INITIAL_STATE
)

process_x_theta_physical_s, process_x_xdot_physical_s, \
process_theta_thetadot_physical_s, measurement_physical_s = \
    plot_disturbances(xvw_physical_s, "Physical", COLOR_PHYSICAL)

process_x_theta_reference_s, process_x_xdot_reference_s, \
process_theta_thetadot_reference_s, measurement_reference_s = \
    plot_disturbances(xvw_reference_s, "Reference", COLOR_REFERENCE)

process_x_theta_robust_s, process_x_xdot_robust_s, \
process_theta_thetadot_robust_s, measurement_robust_s = \
    plot_disturbances(xvw_robust_s, "Worst", COLOR_ROBUST)


plot += [
    [
        {
            "title": r"$\text{Initial state } \mathrm{x} \text{ in }(x, \theta)$",
            "traces": initial_state_x_theta_s,
            "xlabel": r"$x$",
            "ylabel": r"$\theta$",
            "shared_x_axis_identifier": "initial_x",
            "shared_x_axis_identifier": "initial_theta",
        },
        {
            "title": r"$\text{Initial state } \mathrm{x} \text{ in }(x, \dot x)$",
            "traces": initial_state_x_xdot_s,
            "xlabel": r"$x$",
            "ylabel": r"$\dot x$",
            "shared_x_axis_identifier": "initial_x",
        },
        {
            "title": r"$\text{Initial state } \mathrm{x} \text{ in }(\theta, \dot \theta)$",
            "traces": initial_state_theta_thetadot_s,
            "xlabel": r"$\theta$",
            "ylabel": r"$\dot \theta$",
            "shared_x_axis_identifier": "initial_theta",
        },
        {
            "title": r"$\text{Ambiguity radii } r_v \text{ and } r_w$",
            "traces": radii_trace,
            "xlabel": r"$r_v$",
            "ylabel": r"$r_w$",
        },
    ],
    [
        {
            "title": r"$\text{Physical process disturbance } v \text{ in }(x, \theta)$",
            "traces": process_x_theta_physical_s,
            "xlabel": r"$x$",
            "ylabel": r"$\theta$",
            "shared_x_axis_identifier": "process_x",
            "shared_y_axis_identifier": "process_theta",
        },
        {
            "title": r"$\text{Physical process disturbance } v \text{ in }(x, \dot x)$",
            "traces": process_x_xdot_physical_s,
            "xlabel": r"$x$",
            "ylabel": r"$\dot x$",
            "shared_x_axis_identifier": "process_x",
            "shared_y_axis_identifier": "process_xdot",
        },
        {
            "title": r"$\text{Physical process disturbance } v \text{ in }(\theta, \dot \theta)$",
            "traces": process_theta_thetadot_physical_s,
            "xlabel": r"$\theta$",
            "ylabel": r"$\dot \theta$",
            "shared_x_axis_identifier": "process_theta",
            "shared_y_axis_identifier": "process_thetadot",
        },
        {
            "title": r"$\text{Physical measurement disturbance } w$",
            "traces": measurement_physical_s,
            "xlabel": r"$x$",
            "ylabel": r"$\theta$",
            "shared_x_axis_identifier": "measurement_x",
            "shared_y_axis_identifier": "measurement_theta",
        },
    ],
    [
        {
            "title": r"$\text{Reference process disturbance } v \text{ in }(x, \theta)$",
            "traces": process_x_theta_reference_s,
            "xlabel": r"$x$",
            "ylabel": r"$\theta$",
            "shared_x_axis_identifier": "process_x",
            "shared_y_axis_identifier": "process_theta",
        },
        {
            "title": r"$\text{Reference process disturbance } v \text{ in }(x, \dot x)$",
            "traces": process_x_xdot_reference_s,
            "xlabel": r"$x$",
            "ylabel": r"$\dot x$",
            "shared_x_axis_identifier": "process_x",
            "shared_y_axis_identifier": "process_xdot",
        },
        {
            "title": r"$\text{Reference process disturbance } v \text{ in }(\theta, \dot \theta)$",
            "traces": process_theta_thetadot_reference_s,
            "xlabel": r"$\theta$",
            "ylabel": r"$\dot \theta$",
            "shared_x_axis_identifier": "process_theta",
            "shared_y_axis_identifier": "process_thetadot",
        },
        {
            "title": r"$\text{Reference measurement disturbance } w$",
            "traces": measurement_reference_s,
            "xlabel": r"$x$",
            "ylabel": r"$\theta$",
            "shared_x_axis_identifier": "measurement_x",
            "shared_y_axis_identifier": "measurement_theta",
        },
    ],
    [
        {
            "title": r"$\text{Worst-case process disturbance } v \text{ in }(x, \theta)$",
            "traces": process_x_theta_robust_s,
            "xlabel": r"$x$",
            "ylabel": r"$\theta$",
            "shared_x_axis_identifier": "process_x",
            "shared_y_axis_identifier": "process_theta",
        },
        {
            "title": r"$\text{Worst-case process disturbance } v \text{ in }(x, \dot x)$",
            "traces": process_x_xdot_robust_s,
            "xlabel": r"$x$",
            "ylabel": r"$\dot x$",
            "shared_x_axis_identifier": "process_x",
            "shared_y_axis_identifier": "process_xdot",
        },
        {
            "title": r"$\text{Worst-case process disturbance } v \text{ in }(\theta, \dot \theta)$",
            "traces": process_theta_thetadot_robust_s,
            "xlabel": r"$\theta$",
            "ylabel": r"$\dot \theta$",
            "shared_x_axis_identifier": "process_theta",
            "shared_y_axis_identifier": "process_thetadot",
        },
        {
            "title": r"$\text{Worst-case measurement disturbance } w$",
            "traces": measurement_robust_s,
            "xlabel": r"$x$",
            "ylabel": r"$\theta$",
            "shared_x_axis_identifier": "measurement_x",
            "shared_y_axis_identifier": "measurement_theta",
        },
    ],
    [
        {
            "title": r"$\text{Process disturbance } v \text{ in }(x, \theta)$",
            "traces": process_x_theta_physical_s[::2] + \
                        process_x_theta_reference_s[::2] + \
                        process_x_theta_robust_s[::2],
            "xlabel": r"$x$",
            "ylabel": r"$\theta$",
            "shared_x_axis_identifier": "process_x",
            "shared_y_axis_identifier": "process_theta",
        },
        {
            "title": r"$\text{Process disturbance } v \text{ in }(x, \dot x)$",
            "traces": process_x_xdot_physical_s[::2] + \
                        process_x_xdot_reference_s[::2] + \
                        process_x_xdot_robust_s[::2],
            "xlabel": r"$x$",
            "ylabel": r"$\dot x$",
            "shared_x_axis_identifier": "process_x",
            "shared_y_axis_identifier": "process_xdot",
        },
        {
            "title": r"$\text{Process disturbance } v \text{ in }(\theta, \dot \theta)$",
            "traces": process_theta_thetadot_physical_s[::2] + \
                        process_theta_thetadot_reference_s[::2] + \
                        process_theta_thetadot_robust_s[::2],
            "xlabel": r"$\theta$",
            "ylabel": r"$\dot \theta$",
            "shared_x_axis_identifier": "process_theta",
            "shared_y_axis_identifier": "process_thetadot",
        },
        {
            "title": r"$\text{Measurement disturbance } w$",
            "traces": measurement_physical_s[::2] + \
                      measurement_reference_s[::2] + \
                      measurement_robust_s[::2],
            "xlabel": r"$x$",
            "ylabel": r"$\theta$",
            "shared_x_axis_identifier": "measurement_x",
            "shared_y_axis_identifier": "measurement_theta",
        },
    ],
]

build_plotly_plot(
    plot,
    title="Robust Pendulum with Random Parameters",
    open_browser=False,
    output_html=SAVE_FOLDER / "analysis.html",
    hover_mode="closest",
)

# Note: requires Google Chrome to be installed and kaleido
# if not VISUALIZE_DISTURBANCES_ONLY:
#     plot_cost_histogram = [
#         [
#             {
#                 "title": "",
#                 "traces": [
#                     mean_avg_cost_histogram_physical,
#                     mean_avg_cost_histogram_reference,
#                     mean_avg_cost_histogram_robust,
#                 ],
#                 "xlabel": "",
#                 "ylabel": "",
#             }
#         ]
#     ]

#     fig = build_plotly_plot(
#         plot_cost_histogram,
#         open_browser=False,
#         bg_color = Color.WHITE,
#         output_svg="out/mean_avg_cost_histogram.svg"
#     )
