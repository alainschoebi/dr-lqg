# Typing
from typing import TypeVar, Generic, cast, Optional

# NumPy
import numpy as np

# Python
from pathlib import Path

# DR-LQG
from drlqg.distributions import Normal
from drlqg.systems import LinearZeroMeanGaussianSystem, \
    LTIZeroMeanGaussianSystem
from drlqg.controllers import LQGZeroMeanController
from drlqg.disturbances import ZeroMeanNormalDisturbance, \
    StationaryZeroMeanNormalDisturbancesXVW
from drlqg.game import DRGame, DRLinearStationaryZeroMeanGaussianGame, \
    DRLinearZeroMeanGaussianGame, DRAffineStationaryGaussian1DGame, \
    DRStationaryGame
from drlqg.minmax import BestResponseIterations
from drlqg.utils import OUT_FOLDER

# Utils
from alutils import Pose

GameType = TypeVar("GameType", bound=DRGame)

class ExperimentSetup(Generic[GameType]):

    def __init__(
            self,
            game: GameType,
            title: str,
            filename: str,
            *,
            subtitle_ibr: str = "",
            subtitle_fw: str = "",
        ) -> None:
        self.game = game
        self.title = title
        self.filename = filename
        self.subtitle_ibr = subtitle_ibr
        self.subtitle_fw = subtitle_fw

    @property
    def stationary(self) -> bool:
        return isinstance(self.game, DRStationaryGame)

    def _add_output_html_to_kwargs(self, prefix: str, **kwargs) -> dict:
        """
        Add the output HTML path to the kwargs dictionary.
        """
        if "output_html" not in kwargs:
            kwargs["output_html"] = \
                OUT_FOLDER / f"{prefix}_{self.filename}.html"
        return kwargs

    def iterated_best_response(
            self,
            export_folder: Optional[str | Path] = None,
            **kwargs
        ) -> None:
        if not isinstance(self.game, (DRLinearZeroMeanGaussianGame,
                                      DRAffineStationaryGaussian1DGame)):
            raise TypeError(
                "The game must be an instance of " +
                "`DRLinearZeroMeanGaussianGame` or " +
                "`DRAffineStationaryGaussian1DGame`."
            )
        kwargs = self._add_output_html_to_kwargs(
            f"ibr_{'non' if not self.stationary else ''}stationary", **kwargs
        )
        details = self.game.solve_iterated_best_response(
            title=f"Iterated Best Response - {self.title} {self.subtitle_ibr}",
            **kwargs
        )

        if export_folder is not None:
            def export_xvw(xvw: StationaryZeroMeanNormalDisturbancesXVW,
                        path: str) -> None:
                xvw.export_npz(f"{path}.npz")
            details.export_to_folder(
                folder=export_folder,
                x_export_fct=None,
                y_export_fct=export_xvw,
            )

    def frank_wolfe(
            self,
            max_num_iterations: int = 500,
            stop_with_upper_bound: bool = False,
            export: Optional[str | Path] = None,
            **kwargs
        ) -> None:
        if not isinstance(self.game, DRLinearZeroMeanGaussianGame):
            raise TypeError(
                "The game must be an instance of " +
                "`DRLinearZeroMeanGaussianGame`."
            )
        kwargs = self._add_output_html_to_kwargs(
            "frank_wolfe", **kwargs
        )
        _, _, details = self.game.solve_max_min_via_frank_wolfe(
            visualize=True,
            title=f"Frank-Wolfe - {self.title} {self.subtitle_fw}",
            max_num_iterations=max_num_iterations,
            stop_with_upper_bound=stop_with_upper_bound,
            return_details=True,
            **kwargs
        )
        if export is not None:
            if not isinstance(self.game,
                              DRLinearStationaryZeroMeanGaussianGame):
                raise NotImplementedError("Exporting not supported.")

            def export_xvw(xvw: StationaryZeroMeanNormalDisturbancesXVW,
                           path: str) -> None:
                xvw.export_npz(f"{path}.npz")
            _, _, _, _, bri = details
            bri = cast(
                BestResponseIterations[
                    LQGZeroMeanController,
                    StationaryZeroMeanNormalDisturbancesXVW
                ], bri
            )
            bri.export_to_folder(
                folder=export,
                x_export_fct=None,
                y_export_fct=export_xvw,
            )

    def frank_wolfe_for_partial_ibr(
            self,
            max_num_iterations: int = 500,
            stop_with_upper_bound: bool = False,
            **kwargs
        ) -> None:
        if not isinstance(self.game, DRLinearZeroMeanGaussianGame):
            raise TypeError(
                "The game must be an instance of " +
                "`DRLinearZeroMeanGaussianGame`."
            )
        kwargs = self._add_output_html_to_kwargs(
            "frank_wolfe_for_partial_ibr", **kwargs
        )
        self.game.solve_max_min_via_frank_wolfe(
            visualize=True,
            title=f"Frank-Wolfe (Partial IBR, i.e., step size = 1/(k+1)) - {self.title} {self.subtitle_fw}",
            step_size="partial_ibr",
            max_num_iterations=max_num_iterations,
            stop_with_upper_bound=stop_with_upper_bound,
            **kwargs
        )

    def frank_wolfe_for_ibr(
            self,
            max_num_iterations: int = 50,
            stop_with_upper_bound: bool = False,
            **kwargs
        ) -> None:
        if not isinstance(self.game, DRLinearZeroMeanGaussianGame):
            raise TypeError(
                "The game must be an instance of " +
                "`DRLinearZeroMeanGaussianGame`."
            )
        kwargs = self._add_output_html_to_kwargs(
            "frank_wolfe_for_ibr", **kwargs
        )
        self.game.solve_max_min_via_frank_wolfe(
            visualize=True,
            title=f"Frank-Wolfe (IBR, i.e., step size = 1) - " +
                  f"{self.title} {self.subtitle_fw}",
            step_size="one",
            max_num_iterations=max_num_iterations,
            stop_with_upper_bound=stop_with_upper_bound,
            **kwargs
        )

    def stationary_vs_nonstationary(
            self, **kwargs
        ) -> None:
        if not isinstance(self.game, DRLinearStationaryZeroMeanGaussianGame):
            raise TypeError(
                "The game must be an instance of " +
                "`DRLinearStationaryZeroMeanGaussianGame`."
            )
        kwargs = self._add_output_html_to_kwargs(
            "stationary_vs_nonstationary", **kwargs
        )
        self.game.stationary_vs_nonstationary_analysis(
            title=f"Stationary vs Nonstationary Disturbances - {self.title}",
            **kwargs
        )

# Random seed for reproducibility
np.random.seed(3)

# Stationary linear zero-mean Gaussian games
library_linear_stationary_zero_mean_gaussian: \
    dict[str, ExperimentSetup[DRLinearStationaryZeroMeanGaussianGame]] = {
    "1d_a": ExperimentSetup(
        game=DRLinearStationaryZeroMeanGaussianGame(
            LTIZeroMeanGaussianSystem(
                A=2.5,
                B=2,
                C=1,
                Q=1,
                P=2,
                R=1,
                v_cov=1,  # useless
                w_cov=1,  # useless
                time_horizon=5,
            ),
            x_reference=Normal(0, 0),
            v_reference=Normal(0, 1),
            w_reference=Normal(0, 4),
            r_x_bound=0,
            r_v_bound=7,
            r_w_bound=4,
        ),
        title="1D Example (A)",
        filename="1d_example_a",
    ),
    "2d_a": ExperimentSetup(
        game=DRLinearStationaryZeroMeanGaussianGame(
            LTIZeroMeanGaussianSystem(
                A=np.array([[0, 1], [-1, -2]]),
                B=np.eye(2),
                C=np.array([[0, 0], [0, 1]]),
                Q=np.eye(2),
                P=np.eye(2),
                R=3 * np.eye(2),
                v_cov=np.eye(2),  # useless
                w_cov=np.eye(2),  # useless
                time_horizon=2,
            ),
            x_reference=Normal(np.zeros(2), np.zeros((2, 2))),
            v_reference=Normal(np.zeros(2), 1 * np.eye(2)),
            w_reference=Normal(np.zeros(2), 3 * np.eye(2)),
            r_x_bound=0,
            r_v_bound=7,
            r_w_bound=4,
        ),
        title="2D Example (A)",
        subtitle_ibr="with convergence",
        filename="2d_example_a"
    ),
    "2d_b": ExperimentSetup(
        game=DRLinearStationaryZeroMeanGaussianGame(
            LTIZeroMeanGaussianSystem(
                A=np.array([
                    [0.8, 0.2],
                    [0.2, 0.3],
                ]),
                B=np.eye(2),
                C=np.eye(2),
                Q=np.zeros((2, 2)),
                P=np.eye(2),
                R=np.array([
                    [0.2, 0.],
                    [0., 0.9],
                ]),
                v_cov=np.zeros((2, 2)), # useless
                w_cov=np.zeros((2, 2)), # useless
                time_horizon=2,
            ),
            x_reference=Normal(np.zeros(2), np.zeros((2, 2))),
            v_reference=Normal(np.zeros(2), np.eye(2)),
            w_reference=Normal(np.zeros(2), np.eye(2)),
            r_x_bound=0,
            r_v_bound=7,
            r_w_bound=4,
        ),
        title="2D Example (B)",
        subtitle_ibr="without convergence",
        filename="2d_example_b"
    ),
    "2d_c": ExperimentSetup(
        game=DRLinearStationaryZeroMeanGaussianGame(
            LTIZeroMeanGaussianSystem(
                A=np.array([
                    [np.cos(0.5), -np.sin(0.5)], # approx 30°
                    [np.sin(0.5),  np.cos(0.5)],
                ]),
                #A=np.array([
                #    [0, -1],
                #    [1,  0],
                #]),
                B=np.eye(2),
                C=np.eye(2),
                Q=np.eye(2),
                P=np.eye(2),
                R=np.eye(2),
                v_cov=np.zeros((2, 2)),  # useless
                w_cov=np.zeros((2, 2)),  # useless
                time_horizon=10,
            ),
            x_reference=Normal(np.zeros(2), np.array([[10**2, 0],
                                                      [0, 0.1**2]])),
            v_reference=Normal(np.zeros(2), 0.1**2 * np.eye(2)),
            w_reference=Normal(np.zeros(2), np.eye(2)),
            r_x_bound=0,
            r_v_bound=0.1,
            r_w_bound=5,
        ),
        title="2D Example (C)",
        filename="2d_example_c"
    ),
    "2d_d": ExperimentSetup(
        game=DRLinearStationaryZeroMeanGaussianGame(
            LTIZeroMeanGaussianSystem.random(2, 2, 2, 5),
            x_reference=Normal(np.zeros(2), np.zeros((2, 2))),
            v_reference=Normal(np.zeros(2), np.zeros((2, 2))),
            w_reference=Normal(np.zeros(2), np.diag([1, 4])),
            r_x_bound=0,
            r_v_bound=0,
            r_w_bound=2,
        ),
        title="2D Example (D)",
        filename="2d_example_d"
    ),
    "2d_e": ExperimentSetup(
        game=DRLinearStationaryZeroMeanGaussianGame(
            LTIZeroMeanGaussianSystem(
                A=np.array([
                    [0.87, -0.48], # approx 30°
                    [0.5,  0.87],
                ]),
                B=np.eye(2),
                C=np.eye(2),
                Q=np.eye(2),
                P=np.eye(2),
                R=np.array([
                    [0.2, 0.],
                    [0., 0.9],
                ]),
                v_cov=np.zeros((2, 2)),  # useless
                w_cov=np.zeros((2, 2)),  # useless
                time_horizon=10,
            ),
            x_reference=Normal(np.zeros(2), np.zeros((2,2))),
            v_reference=Normal(np.zeros(2), np.diag([0.5, 2])),
            w_reference=Normal(np.zeros(2), np.eye(2)),
            r_x_bound=0,
            r_v_bound=2,
            r_w_bound=5,
        ),
        title="2D Example (E)",
        filename="2d_example_e"
    ),
    "nd_a": ExperimentSetup(
        game=DRLinearStationaryZeroMeanGaussianGame(
            system=LTIZeroMeanGaussianSystem.random(
                n=3, m=5, p=4, T=8
            ),
            x_reference=Normal(np.zeros(3), np.zeros((3, 3))),
            v_reference=Normal(np.zeros(3), np.diag([3, 8, 2])),
            w_reference=Normal(np.zeros(4), np.diag([1, 4, 2, 5])),
            r_x_bound=0,
            r_v_bound=4,
            r_w_bound=5,
        ),
        title="N-dimensional Example (A)",
        filename="nd_example_a",
    ),
    "nd_b": ExperimentSetup(
        game=DRLinearStationaryZeroMeanGaussianGame(
            system=LinearZeroMeanGaussianSystem.random(
                n=5, m=5, p=2, T=8,
            ),
            x_reference=Normal(np.zeros(5), np.zeros((5, 5))),
            v_reference=Normal(np.zeros(5), np.diag([8, 4, 2, 3, 1])),
            w_reference=Normal(np.zeros(2), np.diag([2, 3])),
            r_x_bound=0,
            r_v_bound=4,
            r_w_bound=1,
        ),
        title="N-dimensional Example (B)",
        filename="nd_example_b",
    ),
    "nd_c": ExperimentSetup(
        game=DRLinearStationaryZeroMeanGaussianGame(
            system=LinearZeroMeanGaussianSystem.random(
                n=8, m=4, p=7, T=20,
            ),
            x_reference=Normal.random(8, zero_mean=True),
            v_reference=Normal.random(8, zero_mean=True),
            w_reference=Normal.random(7, zero_mean=True),
            r_x_bound=0,
            r_v_bound=3,
            r_w_bound=2,
        ),
        title="N-dimensional Example (C)",
        filename="nd_example_c",
    ),
}

R_30 = Pose.from_angle_and_axis(30, np.array([0, 0, 1]), degrees=True).R[:2, :2]

# Nonstationary linear zero-mean Gaussian games
library_linear_nonstationary_zero_mean_gaussian: \
    dict[str, ExperimentSetup[DRLinearZeroMeanGaussianGame]] = {
    "1d_i": ExperimentSetup(
        game=DRLinearZeroMeanGaussianGame(
            system=LinearZeroMeanGaussianSystem.from_lists(
                A_t=[1.5, 2.0, 1.8, 1.6],
                B_t=[3, 9, 2, 1],
                C_t=[2, 1, 3, 4],
                Q_t=[0, 12, 2, 45],
                P=7,
                R_t=[1, 1, 1, 1],
                v_t_cov=[0, 0, 0, 0], # useless
                w_t_cov=[0, 0, 0, 0], # useless
                time_horizon=4,
            ),
            x_reference=Normal(0, 3**2),
            v_t_reference=ZeroMeanNormalDisturbance(
                lambda t: t**2 + (t==0) * 10**2, 4
            ),
            w_t_reference=ZeroMeanNormalDisturbance(lambda t: (7 - t)**2, 4),
            r_x_bound=2,
            r_v_t_bound=lambda t: (2 * t)**2,
            r_w_t_bound=lambda t: (4 - t)**2,
        ),
        title="1D Example (I, nonstationary)",
        filename="1d_example_nonstationary_i",
    ),
    "2d_a": ExperimentSetup(
        game=library_linear_stationary_zero_mean_gaussian["2d_a"].game \
             .as_nonstationary_game(),
        title="2D Example (A, nonstationary)",
        filename="2d_example_nonstationary_a",
    ),
    "2d_b": ExperimentSetup(
        game=library_linear_stationary_zero_mean_gaussian["2d_b"].game \
             .as_nonstationary_game(),
        title="2D Example (B, nonstationary)",
        filename="2d_example_nonstationary_b",
    ),
    "2d_c": ExperimentSetup(
        game=library_linear_stationary_zero_mean_gaussian["2d_c"].game \
             .as_nonstationary_game(),
        title="2D Example (C, nonstationary)",
        filename="2d_example_nonstationary_c",
    ),
    "2d_i": ExperimentSetup(
        game=DRLinearZeroMeanGaussianGame(
            system=LinearZeroMeanGaussianSystem.from_lists(
                A_t=[
                    np.array([[0.8, 0.2], [0.2, 0.3]]),
                    np.array([[0.9, 0.1], [0.1, 0.4]]),
                    np.array([[1.9, 2.1], [3.1, 0.4]]),
                ],
                B_t=[np.eye(2), 4 * np.eye(2), np.eye(2)],
                C_t=[np.eye(2), np.array([[0, 0], [0, 1]]), np.eye(2)],
                Q_t=[np.eye(2), np.zeros((2, 2)), np.eye(2)],
                P=5 * np.eye(2),
                R_t=[
                    np.array([[0.2, 0], [0, 0.9]]),
                    np.array([[0.3, 0], [0, 1]]),
                    np.eye(2)
                ],
                v_t_cov=[
                    np.zeros((2, 2)),
                    np.zeros((2, 2)),
                    np.zeros((2, 2))
                ], # useless
                w_t_cov=[
                    np.zeros((2, 2)),
                    np.zeros((2, 2)),
                    np.zeros((2, 2))
                ], # useless
                time_horizon=3,
            ),
            x_reference=Normal(np.zeros(2), np.zeros((2, 2))),
            v_t_reference=ZeroMeanNormalDisturbance(
                lambda t: np.diag([(1+t)**2, 3]), 3,
            ),
            w_t_reference=ZeroMeanNormalDisturbance(
                lambda t: np.eye(2) + (t==2) * 8, 3
            ),
            r_x_bound=0,
            r_v_t_bound=lambda t: 2,
            r_w_t_bound=lambda t: 2,
        ),
        title="2D Example (nonstationary, I)",
        filename="2d_example_nonstationary_i",
    ),
    "2d_j": ExperimentSetup(
        game=DRLinearZeroMeanGaussianGame(
            system=LinearZeroMeanGaussianSystem.random(2, 2, 2, 4),
            x_reference=Normal(
                np.zeros(2), R_30 @ np.diag([5**2, 0]) @ R_30.T,
            ),
            v_t_reference=ZeroMeanNormalDisturbance(
                lambda t: np.array([[0, 0], [0, 1]]) if t == 1 \
                          else np.diag([(1+t)**2, 3]),
                4,
            ),
            w_t_reference=ZeroMeanNormalDisturbance(
                lambda t: np.eye(2) + (t==2) * 8, 4,
            ),
            r_x_bound=0,
            r_v_t_bound=lambda t: 0 if t == 1 else 2,
            r_w_t_bound=lambda t: 1 + 3*t,
        ),
        title="2D Example (nonstationary, J)",
        filename="2d_example_nonstationary_j",
    ),
    "nd_i": ExperimentSetup(
        game=DRLinearZeroMeanGaussianGame(
            system=LinearZeroMeanGaussianSystem.random(4, 3, 2, 5),
            x_reference=Normal(
                np.zeros(4),
                np.diag([4, 2, 1, 3]),
            ),
            v_t_reference=ZeroMeanNormalDisturbance(
                lambda t: np.diag([1 + t, 2, 3 + t, 9 - t]), 5
            ),
            w_t_reference=ZeroMeanNormalDisturbance(
                lambda t: np.diag([1 + 3 * t, 2 + t**2]), 5
            ),
            r_x_bound=1,
            r_v_t_bound=lambda t: t**2 + t,
            r_w_t_bound=lambda t: 1 + 2 * t,
        ),
        title="N-dimensional Example (nonstationary, i)",
        filename="nd_example_nonstationary_i",
    ),
}
