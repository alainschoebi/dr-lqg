# Typing
from typing import Optional, Dict

# NumPy
import numpy as np
from numpy.typing import NDArray

# Python
from tqdm import tqdm
from pathlib import Path
import argparse

# Matplotlib
import matplotlib.pyplot as plt

# Plotly
from plotly import graph_objects as go

# DR-LQG
from drlqg.distributions import Normal
from drlqg.systems import LTIZeroMeanGaussianSystem
from drlqg.controllers import LQGZeroMeanController
from drlqg.utils import OUT_FOLDER
from drlqg.examples.pendulum import InvertedPendulum, CONFIG_PENDULUM, \
    LinearizedInvertedPendulum

# Utils
from alutils import Color, get_logger
from alutils.plotly import build_plotly_plot
from alutils.video import generate_video

# Logging
import logging
logger = get_logger(__name__)

def numerical_stability_experiment(
        system: LTIZeroMeanGaussianSystem,
        initial_state: Normal,
        time_horizons: list[int] = list(range(1, 100, 5)),
        output_html: Path | str = OUT_FOLDER / "numerical_issues.html",
        save_to_folder: Optional[Path | str] = OUT_FOLDER / "numerical_issues",
        render_videos: bool = False,
    ) -> None:

    # Create output folder if it does not exist
    if save_to_folder is not None:
        save_to_folder = Path(save_to_folder)
        if not save_to_folder.parent.exists():
            raise RuntimeError(
                f"Output folder parent {save_to_folder.parent} does not exist."
            )
        save_to_folder.mkdir(exist_ok=True)

    # Verify system
    if not isinstance(system, LTIZeroMeanGaussianSystem):
        raise TypeError(
            "The system should be a `LTIZeroMeanGaussianSystem`."
        )
    if system.is_finite_horizon:
        raise ValueError(
            "The system should be an infinite horizon system."
        )

    # Initialize lists to store results
    J_dp_s, J_batch_s = [], []

    U_y_s, U_eta_s, S_s = [], [], []

    P_s = []

    HUC_I_L_s, HUC_I_G_s, HU_s = [], [], []

    UCL_s, UCG_s = [], []

    P_x_s, P_v_s, P_w_s = [], [], []

    # Loop over time horizons
    T_s = time_horizons
    for T in tqdm(T_s, total=len(T_s), desc="Numerical Stability"):

        # System with time horizon T
        system.change_horizon(T)

        # LQG controller
        lqg = LQGZeroMeanController(system, initial_state)

        # Expected cost using dynamic programming
        J_dp = lqg.analytical_expected_cost(
            system, initial_state, mode="dp"
        )

        # Expected cost using batch affine controller
        J_batch = lqg.analytical_expected_cost(
            system, initial_state, mode="batch_via_affine"
        )

        # Compute matrices
        (UCL, UCG, U_eta), (HUC_I_L, HUC_I_G, HU) = \
            lqg.analytical_expected_cost_useful_matrices(system)

        _, _, S, s = lqg._compute_batch_Uq_purified_outputs(
            init_model_state=np.zeros(system.n),
            system=system,
            return_S_s=True,
        )

        P_x, P_v, P_w = lqg.expected_cost_P_matrices(system)

        # Save results
        J_dp_s.append(J_dp)
        J_batch_s.append(J_batch)

        P_s.append(lqg.lqr_controller.P_t(0))

        UCL_s.append(UCL)
        UCG_s.append(UCG)

        U_y_s.append(lqg.U)
        U_eta_s.append(U_eta)
        S_s.append(S)

        HU_s.append(HU)
        HUC_I_L_s.append(HUC_I_L)
        HUC_I_G_s.append(HUC_I_G)

        P_x_s.append(P_x)
        P_v_s.append(P_v)
        P_w_s.append(P_w)

    data = {
        "T_s": T_s,
        "J_dp_s": J_dp_s,
        "J_batch_s": J_batch_s,
        "P_s": P_s,
        "UCL_s": UCL_s,
        "UCG_s": UCG_s,
        "U_y_s": U_y_s,
        "U_eta_s": U_eta_s,
        "S_s": S_s,
        "HU_s": HU_s,
        "HUC_I_L_s": HUC_I_L_s,
        "HUC_I_G_s": HUC_I_G_s,
        "P_x_s": P_x_s,
        "P_v_s": P_v_s,
        "P_w_s": P_w_s,
    }
    data = {k: np.array(v, dtype=object) for k, v in data.items()}

    if save_to_folder:
        save_numerical_stability_experiment_data(
            folder=save_to_folder,
            **data,
        )

    # Plot results
    plot_numerical_stability_experiment(
        title="Numerical Stability",
        output_html=output_html,
        open_browser=False,
        **data,
    )

    # Render videos
    if render_videos:
        if not save_to_folder:
            raise ValueError(
                "Rendering videos requires a valid `save_to_folder` path."
            )
        render_numerical_stability_experiment_videos(
            output_folder=save_to_folder,
            dpi=300,
            **data,
        )

def save_numerical_stability_experiment_data(
        folder: Path | str,
        **kwargs: NDArray
    ) -> None:
    for key, value in kwargs.items():
        np.save(f"{folder}/numerics_{key}.npy", value)
    logger.info(
        "Successfully saved numerical stability experiment data to "
        f"{folder}."
    )

def load_numerical_stability_experiment_data(
        folder: Path | str
    ) -> Dict[str, NDArray]:

    # Verify folder existence
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Folder {folder} does not exist.")

    filename_prefix = folder / "numerics_"
    def load(values: str) -> NDArray:
        filename = filename_prefix / values
        if not filename.exists():
            raise FileNotFoundError(f"File {filename} does not exist.")
        return np.load(filename, allow_pickle=True)

    # Load data from files
    time_horizons = load("T_s.npy")

    J_dp_s = load("J_dp_s.npy")
    J_batch_s = load("J_batch_s.npy")

    P_s = load("P_s.npy")

    UCL_s = load("UCL_s.npy")
    UCG_s = load("UCG_s.npy")

    U_y_s = load("U_y_s.npy")
    U_eta_s = load("U_eta_s.npy")
    S_s = load("S_s.npy")

    HU_s = load("HU_s.npy")
    HUC_I_L_s = load("HUC_I_L_s.npy")
    HUC_I_G_s = load("HUC_I_G_s.npy")

    P_x_s = load("P_x_s.npy")
    P_v_s = load("P_v_s.npy")
    P_w_s = load("P_w_s.npy")

    return {
        "T_s": time_horizons,
        "J_dp_s": J_dp_s,
        "J_batch_s": J_batch_s,
        "P_s": P_s,
        "UCL_s": UCL_s,
        "UCG_s": UCG_s,
        "U_y_s": U_y_s,
        "U_eta_s": U_eta_s,
        "S_s": S_s,
        "HU_s": HU_s,
        "HUC_I_L_s": HUC_I_L_s,
        "HUC_I_G_s": HUC_I_G_s,
        "P_x_s": P_x_s,
        "P_v_s": P_v_s,
        "P_w_s": P_w_s,
    }

def render_numerical_stability_experiment_videos(
        output_folder: Path | str = OUT_FOLDER / "numerical_issues",
        dpi: int = 300,
        **kwargs: NDArray,
    ) -> None:

    # Verify output folder
    output_folder = Path(output_folder)
    if not output_folder.exists():
        raise FileNotFoundError(
            f"Output folder {output_folder} does not exist."
        )

    # Time horizons
    T_s = kwargs["T_s"]

    # Record if matplotlib was interactive
    plt_was_interactive = plt.isinteractive()

    # Loop over the matrices in kwargs using tqdm
    for key, value in tqdm(kwargs.items(), total=len(kwargs),
                           desc="Rendering videos"):
        # Skip scalar values
        if key in ("T_s", "J_dp_s", "J_batch_s"):
            continue

        if not isinstance(value, np.ndarray):
            raise ValueError(
                f"Expected NumPy array for key `{key}`. Got type "
                f"`{type(value)}` instead."
            )
        if not len(value) == len(T_s):
            raise ValueError(
                f"Length of `{key}` ({len(value)}) does not match length of "
                f"T_s ({len(T_s)})."
            )

        # Create folder the key
        key_folder = output_folder / key
        key_folder.mkdir(exist_ok=True)

        # Create figure for each time horizon
        plt.ioff()
        images = []
        for T, v in tqdm(zip(T_s, value), total=len(T_s),
                         desc="Saving images", leave=False):
            fig, ax = plt.subplots()
            v = np.asarray(v, dtype=float)
            ax.imshow(v)
            ax.set_title(f"{key[:-2]} at T={T}")
            plt.colorbar(ax.imshow(v), ax=ax)
            filename = key_folder / f"{key}_T_{T}.png"
            images.append(filename)
            plt.savefig(filename, dpi=dpi)
            plt.close(fig)

        # Render video from images
        generate_video(
            images=images,
            video_filename=output_folder / f"{key}.mp4",
            duration=8,
        )

    # Restore interactive mode if it was on
    if plt_was_interactive: plt.ion()

def plot_numerical_stability_experiment(
        T_s: NDArray,
        J_dp_s: NDArray,
        J_batch_s: NDArray,
        P_s: NDArray,
        UCL_s: NDArray,
        UCG_s: NDArray,
        U_y_s: NDArray,
        U_eta_s: NDArray,
        S_s: NDArray,
        HU_s: NDArray,
        HUC_I_L_s: NDArray,
        HUC_I_G_s: NDArray,
        P_x_s: NDArray,
        P_v_s: NDArray,
        P_w_s: NDArray,
        *,
        title: str = "Numerical Issues",
        output_html: Path | str | None = OUT_FOLDER / "numerical_issues.html",
        open_browser: bool = False,
    ) -> None:

    plot = [
        [
            {
                "title": r"$\text{Optimal expected cost}$",
                "traces": [
                    go.Scatter(
                        x=T_s,
                        y=J_dp_s,
                        mode='lines',
                        name='Dynamic Programming',
                        line=dict(color='blue', width=2, dash='solid')
                    ),
                    go.Scatter(
                        x=T_s,
                        y=J_batch_s,
                        mode='lines',
                        name='Batch Affine',
                        line=dict(color='green', width=2, dash='solid')
                    )
                ],
                "xlabel": r"$\text{Time horizon } T$",
                "ylabel": r"$\text{Expected cost } J^\ast$",
                "ylim": [0, J_dp_s.max() * 1.1],
                "shared_x_axis_identifier": "Ts",
            }
        ],
        [
            {
                "title": r"$\text{LQR Cost Matrix } P_0$",
                "traces": [
                    go.Scatter(
                        x=T_s,
                        y=[np.linalg.norm(P) for P in P_s],
                        mode='lines',
                        name="||P_0||",
                        line=dict(color='gray', width=2, dash='dot')
                    )
                ],
                "xlabel": r"$\text{Time horizon } T$",
                "ylabel": r"$\|P_0\|$",
                #"ylim": [0, 5e4],
                "shared_x_axis_identifier": "Ts",
            }
        ],
        [
            {
                "title": r"$\text{Control Gain Matrices } U^{(y)} \text{ and } U^{(\eta)}$",
                "traces": [
                    go.Scatter(
                        x=T_s,
                        y=[np.linalg.norm(U_eta) for U_eta in U_eta_s],
                        mode='lines',
                        name="||U^eta||",
                        line=dict(color='black', width=2, dash='dot')
                    ),
                    go.Scatter(
                        x=T_s,
                        y=[np.abs(U_eta).max() for U_eta in U_eta_s],
                        mode='lines',
                        name="max |U^eta|",
                        line=dict(color='black', width=2, dash='solid')
                    ),
                    go.Scatter(
                        x=T_s,
                        y=[np.linalg.norm(U_y) for U_y in U_y_s],
                        mode='lines',
                        name="||U^y||",
                        line=dict(color='cyan', width=2, dash='dot')
                    ),
                    go.Scatter(
                        x=T_s,
                        y=[np.abs(U_y).max() for U_y in U_y_s],
                        mode='lines',
                        name="max |U^y|",
                        line=dict(color='cyan', width=2, dash='solid')
                    ),
                ],
                "xlabel": r"$\text{Time horizon } T$",
                "ylabel": r"$\max |U|$",
                "secondary_ylabel": r"$\|U\|$",
                "secondary_y_axis_trace_idx": [0, 2],
                "shared_x_axis_identifier": "Ts",
                "ylim": [0, 600],
                "secondary_ylim": [0, 20e3],
            }
        ],
        [
            {
                "title": r"$\text{Matrix } (HU^{(\eta)}C+I)L$",
                "traces": [
                    go.Scatter(
                        x=T_s,
                        y=[np.linalg.norm(HUC_I_L) for HUC_I_L in HUC_I_L_s],
                        mode='lines',
                        name="||(HUC+I)L||",
                        line=dict(color='purple', width=2, dash='dashdot')
                    ),
                    go.Scatter(
                        x=T_s,
                        y=[np.abs(HUC_I_L).max() for HUC_I_L in HUC_I_L_s],
                        mode='lines',
                        name="max |(HUC+I)L|",
                        line=dict(color='purple', width=2, dash='solid')
                    ),
                ],
                "xlabel": r"$\text{Time horizon } T$",
                "ylabel": r"$\max |.|$",
                "secondary_ylabel": r"$\|.\|$",
                #"ylim": [0, 50],
                #"secondary_ylim": [0, 150],
                "secondary_y_axis_trace_idx": [0],
                "shared_x_axis_identifier": "Ts",
            }
        ],
        [
            {
                "title": r"$\text{Matrices } (HU^{(\eta)}C+I)G, HU^{(\eta)}$",
                "traces": [
                    go.Scatter(
                        x=T_s,
                        y=[np.linalg.norm(HUC_I_G) for HUC_I_G in HUC_I_G_s],
                        mode='lines',
                        name="||(HUC+I)G||",
                        line=dict(color='red', width=2, dash='dashdot')
                    ),
                    go.Scatter(
                        x=T_s,
                        y=[np.abs(HUC_I_G).max() for HUC_I_G in HUC_I_G_s],
                        mode='lines',
                        name="max |(HUC+I)G|",
                        line=dict(color='red', width=2, dash='solid')
                    ),
                    go.Scatter(
                        x=T_s,
                        y=[np.linalg.norm(HU) for HU in HU_s],
                        mode='lines',
                        name="||HU||",
                        line=dict(color='orange', width=2, dash='dashdot')
                    ),
                    go.Scatter(
                        x=T_s,
                        y=[np.abs(HU).max() for HU in HU_s],
                        mode='lines',
                        name="max |HU|",
                        line=dict(color='orange', width=2, dash='solid')
                    ),
                ],
                "xlabel": r"$\text{Time horizon } T$",
                "ylabel": r"$\max |.|$",
                "secondary_ylabel": r"$\|.\|$",
                #"ylim": [0, 3e3],
                #"secondary_ylim": [0, 1e4],
                "secondary_y_axis_trace_idx": [0, 2, 4],
                "shared_x_axis_identifier": "Ts",
            }
        ],
        [
            {
                "title": r"$\text{Matrix } P_{x}$",
                "traces": [
                    go.Scatter(
                        x=T_s,
                        y=[np.trace(P_x) for P_x in P_x_s],
                        mode='lines',
                        name="tr(P_x)",
                        line=dict(color='purple', width=2, dash='dashdot')
                    ),
                    go.Scatter(
                        x=T_s,
                        y=[np.abs(P_x).max() for P_x in P_x_s],
                        mode='lines',
                        name="max |P_x|",
                        line=dict(color='purple', width=2, dash='solid')
                    ),
                ],
                "xlabel": r"$\text{Time horizon } T$",
                "ylabel": r"$\max |P_x|$",
                "secondary_ylabel": r"$\text{Tr}(P_x)$",
                "secondary_y_axis_trace_idx": [0],
                #"ylim": [0, 3e4],
                #"secondary_ylim": [0, 5e4],
                "shared_x_axis_identifier": "Ts",
            }
        ],
        [
            {
                "title": r"$\text{Matrices } P_{v}, P_{w}$",
                "traces": [
                    go.Scatter(
                        x=T_s,
                        y=[np.trace(P_v) for P_v in P_v_s],
                        mode='lines',
                        name="tr(P_v)",
                        line=dict(color='blue', width=2, dash='dashdot')
                    ),
                    go.Scatter(
                        x=T_s,
                        y=[np.abs(P_v).max() for P_v in P_v_s],
                        mode='lines',
                        name="max |P_v|",
                        line=dict(color='blue', width=2, dash='solid')
                    ),
                    go.Scatter(
                        x=T_s,
                        y=[np.trace(P_w) for P_w in P_w_s],
                        mode='lines',
                        name="tr(P_w)",
                        line=dict(color='green', width=2, dash='dashdot')
                    ),
                    go.Scatter(
                        x=T_s,
                        y=[np.abs(P_w).max() for P_w in P_w_s],
                        mode='lines',
                        name="max |P_w|",
                        line=dict(color='green', width=2, dash='solid')
                    )
                ],
                "xlabel": r"$\text{Time horizon } T$",
                "ylabel": r"$\max |.|$",
                "secondary_ylabel": r"$\text{Tr}(.)$",
                "secondary_y_axis_trace_idx": [0, 2],
                #"ylim": [0, 4e6],
                #"secondary_ylim": [0, 8e8],
                "shared_x_axis_identifier": "Ts",
            }
        ],
        [
            {
                "title": r"$\text{Matrix } U^{(\eta)}CL$",
                "traces": [
                    go.Scatter(
                        x=T_s,
                        y=[np.linalg.norm(UCL) for UCL in UCL_s],
                        mode='lines',
                        name="||UCL||",
                        line=dict(
                            color=Color("#480c57").rgb_string(), width=2,
                            dash='dashdot'
                        ),
                    ),
                    go.Scatter(
                        x=T_s,
                        y=[np.abs(UCL).max() for UCL in UCL_s],
                        mode='lines',
                        name="max |UCL|",
                        line=dict(
                            color=Color("#480c57").rgb_string(), width=2,
                            dash='solid'
                        ),
                    ),
                ],
                "xlabel": r"$\text{Time horizon } T$",
                "ylabel": r"$\max |.|$",
                "secondary_ylabel": r"$\|.\|$",
                "secondary_y_axis_trace_idx": [0],
                #"ylim": [0, 25],
                #"secondary_ylim": [0, 25],
                "shared_x_axis_identifier": "Ts",
            }
        ],
        [
            {
                "title": r"$\text{Matrix } U^{(\eta)}CG$",
                "traces": [
                    go.Scatter(
                        x=T_s,
                        y=[np.linalg.norm(UCG) for UCG in UCG_s],
                        mode='lines',
                        name="||UCG||",
                        line=dict(
                            color=Color("#480c57").rgb_string(), width=2,
                            dash='dashdot'
                        ),
                    ),
                    go.Scatter(
                        x=T_s,
                        y=[np.abs(UCG).max() for UCG in UCG_s],
                        mode='lines',
                        name="max |UCG|",
                        line=dict(
                            color=Color("#480c57").rgb_string(), width=2,
                            dash='solid'
                        ),
                    ),
                ],
                "xlabel": r"$\text{Time horizon } T$",
                "ylabel": r"$\max |.|$",
                "secondary_ylabel": r"$\|.\|$",
                "secondary_y_axis_trace_idx": [0],
                #"ylim": [0, 300],
                #"secondary_ylim": [0, 6e3],
                "shared_x_axis_identifier": "Ts",
            }
        ],
    ]
    build_plotly_plot(
        plot,
        title=title,
        output_html=output_html,
        open_browser=open_browser,
    )

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(
        description="Numerical stability experiment on the linear pendulum."
    )
    parser.add_argument(
        "-s", "--time_horizon_step", type=int, default=5,
        help="Step size for time horizons (default: 5)."
    )
    parser.add_argument(
        "-m", "--time_horizon_max", type=int, default=100,
        help="Maximum time horizon (default: 100)."
    )
    parser.add_argument(
        "--output_html", type=str,
        default=str(
            OUT_FOLDER / "numerical_stability" / "numerical_stability.html"
        ),
        help="Output HTML file for the plot " + \
             "(default: out/numerical_stability.html)."
    )
    parser.add_argument(
        "-o", "--save_to_folder", type=str,
        default=str(OUT_FOLDER / "numerical_stability"),
        help="Folder to save the experiment data " + \
             "(default: out/numerical_stability)."
    )
    parser.add_argument(
        "-r", "--render_videos", action="store_true",
        help="Render videos of the numerical stability experiment " + \
             "(default: False)."
    )
    args = parser.parse_args()

    # System
    #non_linear_pendulum = InvertedPendulum.from_yaml(
    #    filename=CONFIG_PENDULUM / "v_high_w_low.yaml",
    #)
    #linear_pendulum = LinearizedInvertedPendulum.from_inverted_pendulum(
    #    non_linear_pendulum,
    #)

    # TODO pick
    linear_pendulum = LinearizedInvertedPendulum.from_inverted_pendulum(
        InvertedPendulum.from_yaml(
            filename=CONFIG_PENDULUM / "v_low_w_high.yaml",
            #filename=CONFIG_PENDULUM / "pen_alain_test.yaml",
        )
    )

    # Initial state
    initial_state = Normal(np.zeros(4), np.diag([0, 0, np.deg2rad(5)**2, 0]))

    # Time horizons
    T_max, step = args.time_horizon_max, args.time_horizon_step
    time_horizons = list(range(1, T_max + 1, step))

    # Run numerical stability experiment
    logger.info(
        "Running numerical stability experiment on the linear pendulum..."
    )
    numerical_stability_experiment(
        system=linear_pendulum,
        initial_state=initial_state,
        time_horizons=time_horizons,
        output_html=args.output_html,
        save_to_folder=args.save_to_folder,
        render_videos=args.render_videos,
    )
