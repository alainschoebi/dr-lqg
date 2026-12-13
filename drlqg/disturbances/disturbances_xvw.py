from __future__ import annotations

# Typing
from typing import Optional, Callable, cast, Iterator

# NumPy
import numpy as np

# Python
from pathlib import Path

# DR-LQG
from drlqg import Timestep, Matrix
from drlqg.distributions import Distribution, Normal, MultivariateNormal
from drlqg.disturbances.disturbances import Disturbance, NormalDisturbance, \
    StationaryDisturbance, StationaryNormalDisturbance, \
    ZeroMeanNormalDisturbance, StationaryZeroMeanNormalDisturbance
from drlqg import visualization as vis
from drlqg.utils.decorators import no_inheritance_method, \
    no_inheritance_classmethod

# Utils
from alutils import get_logger
logger = get_logger(__name__)


class DisturbancesXVW:
    """
    Collection of initial-state, process, and measurement disturbances.

    Assumptions:
        1. The time horizon `T` is a positive finite integer.
        2. The process and measurement disturbances have time horizon `T`.
        3. The dimensions of the initial state and of the process disturbances
           are matching.
    """

    def __init__(
            self,
            x: Distribution,
            v_t: Disturbance,
            w_t: Disturbance,
            T: int,
        ) -> None:
        """
        Initializes a finite-horizon disturbance collection.

        Args:
            x: `Distribution` of the initial state.
            v_t: `Disturbance` describing the process disturbance over time.
            w_t: `Disturbance` describing the measurement disturbance over
                 time.
            T: Positive `int` time horizon.
        """
        if not isinstance(T, int) or T <= 0:
            raise ValueError(
                "The number of timesteps `T` must be a positive integer (>0). "
                "That is, infinite horizons are not supported here."
            )
        self.__T = T

        # Initial state disturbance x
        if not isinstance(x, Distribution):
            raise ValueError(
                "The initial state disturbance `x` must be a `Distribution`."
            )
        self.__x = x.to_ndarray_distribution(ndarray_ok=True)

        # Process disturbance v_t and measurement disturbance w_t
        if not isinstance(v_t, Disturbance) or not isinstance(w_t, Disturbance):
            raise ValueError(
                "The process disturbance `v_t` and measurement disturbance "
                "`w_t` must be `Disturbance` instances."
            )
        self.__v_t = v_t
        self.__w_t = w_t

        if not v_t.time_horizon == T or not w_t.time_horizon == T:
            raise ValueError(
                "The time horizon of the disturbances `v_t` and `w_t` must "
                f"match the collection time horizon `T={T}`."
            )

        if not self.x.dim == v_t.dim:
            raise ValueError(
                "The initial state disturbance `x` and process disturbance "
                "`v_t` must have the same number of dimensions."
            )

    @property
    def T(self) -> int:
        """
        `int`: The number of timesteps `T` in the disturbance collection.
        """
        return self.__T

    @property
    def x(self) -> Distribution[np.ndarray]:
        """
        `Distribution`: The initial state disturbance `x`.
        """
        return self.__x

    @property
    def v_t(self) -> Disturbance:
        """
        `Disturbance`: The process disturbance `v_t`.
        """
        return self.__v_t

    @property
    def w_t(self) -> Disturbance:
        """
        `Disturbance`: The measurement disturbance `w_t`.
        """
        return self.__w_t

    def unpack(self) -> tuple[Distribution[np.ndarray],
                              Disturbance, Disturbance]:
        """
        Return the initial-state, process, and measurement disturbances.

        Returns:
            disturbances: Tuple `(x, v_t, w_t)`.
        """
        return (self.x, self.v_t, self.w_t)

    def __repr__(self) -> str:
        return self.__str__()

    def __str__(self) -> str:
        return (
            f"{self.__class__.__name__}"
            f"(x={self.x!r}, v_t={self.v_t!r}, w_t={self.w_t!r})"
        )

    def latex_list(
            self,
            *,
            decimals: int = 2,
            max_dim: int = 3,
            superscript: str = "",
            num_quad_space: int = 0,
            max_num_timesteps_displayed: int = 3,
        ) -> list[str]:
        r"""
        Format the disturbances as a list of LaTeX strings.

        Optional Args:
            decimals: `int` number of decimal places to display.
            max_dim: `int` maximum distribution dimension to display.
            superscript: `str` appended as a LaTeX superscript to each
                         disturbance symbol.
            num_quad_space: `int` number of leading LaTeX `\quad` spaces.
            max_num_timesteps_displayed: `int` threshold above which the
                                         intermediate timesteps are elided.

        Returns:
            lines: LaTeX strings describing the initial-state, process, and
                   measurement disturbances.

        Note:
            When the horizon exceeds `max_num_timesteps_displayed`, only the
            first two and final timesteps are displayed.
        """
        prespace = r"\quad" * num_quad_space

        lines = [
            (
                "$" + prespace
                + r"\text{Initial state disturbance } "
                + vis.LATEX_X + r"^{" + superscript + r"}: \\ "
                + prespace + r"\quad"
                + self.x.latex(decimals, max_dim)[1:-1] + r"$"
            ),
        ]

        t_indices = range(self.T)
        if self.T > max_num_timesteps_displayed:
            t_indices = [0, 1, None, self.T - 1]

        for t in t_indices:
            if t is None:
                lines.append("$" + prespace + r"\; \vdots$")
                continue
            lines.append(
                "$" + prespace
                + r"\text{Process disturbance } "
                + vis.LATEX_V + "^{" + superscript + "}_{" + str(t) + "}"
                + r"\text{ at time } t = " + str(t) + r": \\"
                + prespace + r"\quad "
                + self.v_t(t).latex(decimals, max_dim)[1:-1] + "$"
            )

        for t in t_indices:
            if t is None:
                lines.append("$" + prespace + r"\; \vdots$")
                continue
            lines.append(
                "$" + prespace
                + r"\text{Measurement disturbance } "
                + vis.LATEX_W + "^{" + superscript + "}_{" + str(t) + "}"
                + r"\text{ at time } t = " + str(t) + r": \\"
                + prespace + r"\quad "
                + self.w_t(t).latex(decimals, max_dim)[1:-1] + "$"
            )

        return lines


class StationaryDisturbancesXVW(DisturbancesXVW):
    """
    Disturbance collection with stationary process and measurement laws.
    """

    def __init__(
            self,
            x: Distribution,
            v: Distribution | StationaryDisturbance,
            w: Distribution | StationaryDisturbance,
            T: int,
        ) -> None:
        """
        Initializes a stationary disturbance collection.

        Args:
            x: `Distribution` of the initial state.
            v: Process distribution or `StationaryDisturbance`.
            w: Measurement distribution or `StationaryDisturbance`.
            T: Positive `int` time horizon.
        """
        if isinstance(v, Distribution):
            v = StationaryDisturbance(v, T)
        elif not isinstance(v, StationaryDisturbance):
            raise ValueError(
                "The process disturbance `v` must be either a "
                "`Distribution` or a `StationaryDisturbance`."
            )

        if isinstance(w, Distribution):
            w = StationaryDisturbance(w, T)
        elif not isinstance(w, StationaryDisturbance):
            raise ValueError(
                "The measurement disturbance `w` must be either a "
                "`Distribution` or a `StationaryDisturbance`."
            )

        super().__init__(x=x, v_t=v, w_t=w, T=T)

    @property
    def v_t(self) -> StationaryDisturbance:
        """
        `StationaryDisturbance`: The stationary process disturbance `v_t`.
        """
        return cast(StationaryDisturbance, super().v_t)

    @property
    def w_t(self) -> StationaryDisturbance:
        """
        `StationaryDisturbance`: The stationary measurement disturbance `w_t`.
        """
        return cast(StationaryDisturbance, super().w_t)

    @property
    def v(self) -> Distribution[np.ndarray]:
        """
        `Distribution`: The stationary process disturbance `v`.
        """
        return self.v_t.p

    @property
    def w(self) -> Distribution[np.ndarray]:
        """
        `Distribution`: The stationary measurement disturbance `w`.
        """
        return self.w_t.p

    def unpack_stationary(self) -> tuple[Distribution[np.ndarray],
                                         Distribution[np.ndarray],
                                         Distribution[np.ndarray]]:
        """
        Return the stationary disturbance distributions.

        Returns:
            disturbances: Tuple `(x, v, w)`.
        """
        return (self.x, self.v, self.w)

    def __iter__(self) -> Iterator[Distribution[np.ndarray]]:
        """
        Iterate over the stationary disturbances `(x, v, w)`.

        Returns:
            disturbances: Iterator over `x`, `v`, and `w`.
        """
        return iter(self.unpack_stationary())

    def latex_list(
            self,
            *,
            decimals: int = 2,
            max_dim: int = 3,
            superscript: str = "",
            num_quad_space: int = 0,
            max_num_timesteps_displayed: int = 3,
        ) -> list[str]:
        r"""
        Format the stationary disturbances as a list of LaTeX strings.

        Optional Args:
            decimals: `int` number of decimal places to display.
            max_dim: `int` maximum distribution dimension to display.
            superscript: `str` appended as a LaTeX superscript to each
                         disturbance symbol.
            num_quad_space: `int` number of leading LaTeX `\quad` spaces.
            max_num_timesteps_displayed: Retained for compatibility with
                                         `DisturbancesXVW.latex_list`.

        Returns:
            lines: LaTeX strings describing `x`, `v`, and `w`.
        """
        prespace = r"\quad" * num_quad_space

        return [
            (
                "$" + prespace
                + r"\text{Initial state disturbance } "
                + vis.LATEX_X + r"^{" + superscript + r"}: \\ "
                + prespace + r"\quad"
                + self.x.latex(decimals, max_dim)[1:-1] + "$"
            ),
            (
                "$" + prespace
                + r"\text{Process disturbance } "
                + vis.LATEX_V + r"^{" + superscript + r"}: \\ "
                + prespace + r"\quad"
                + self.v.latex(decimals, max_dim)[1:-1] + "$"
            ),
            (
                "$" + prespace
                + r"\text{Measurement disturbance } "
                + vis.LATEX_W + r"^{" + superscript + r"}: \\ "
                + prespace + r"\quad"
                + self.w.latex(decimals, max_dim)[1:-1] + "$"
            ),
        ]


class NormalDisturbancesXVW(DisturbancesXVW):
    """
    Disturbance collection whose component distributions are Gaussian.
    """

    def __init__(
            self,
            x: Normal,
            v_t: NormalDisturbance,
            w_t: NormalDisturbance,
            T: int,
        ) -> None:
        """
        Initializes a Gaussian disturbance collection.

        Args:
            x: `Normal` initial-state distribution.
            v_t: `NormalDisturbance` describing the process disturbance.
            w_t: `NormalDisturbance` describing the measurement disturbance.
            T: Positive `int` time horizon.
        """
        if not isinstance(x, Normal):
            raise ValueError(
                "The initial state disturbance `x` must be a `Normal`."
            )

        if not isinstance(v_t, NormalDisturbance):
            raise ValueError(
                "The process disturbance `v_t` must be a `NormalDisturbance`."
            )

        if not isinstance(w_t, NormalDisturbance):
            raise ValueError(
                "The measurement disturbance `w_t` must be a "
                "`NormalDisturbance`."
            )

        super().__init__(x=x, v_t=v_t, w_t=w_t, T=T)

    @property
    def x(self) -> MultivariateNormal:
        """
        `MultivariateNormal`: The normal initial state disturbance `x`.
        """
        return cast(MultivariateNormal, super().x)

    @property
    def v_t(self) -> NormalDisturbance:
        """
        `NormalDisturbance`: The normal process disturbance `v_t`.
        """
        return cast(NormalDisturbance, super().v_t)

    @property
    def w_t(self) -> NormalDisturbance:
        """
        `NormalDisturbance`: The normal measurement disturbance `w_t`.
        """
        return cast(NormalDisturbance, super().w_t)

    def unpack(self) \
        -> tuple[MultivariateNormal, NormalDisturbance, NormalDisturbance]:
        """
        Return the Gaussian disturbances.

        Returns:
            disturbances: Tuple `(x, v_t, w_t)` with narrowed Gaussian types.
        """
        return cast(
            tuple[MultivariateNormal, NormalDisturbance, NormalDisturbance],
            super().unpack()
        )


class StationaryNormalDisturbancesXVW(
        StationaryDisturbancesXVW,
        NormalDisturbancesXVW,
    ):
    """
    Gaussian disturbance collection with stationary process and measurement
    laws.
    """

    def __init__(
            self,
            x: Normal,
            v: Normal | StationaryNormalDisturbance,
            w: Normal | StationaryNormalDisturbance,
            T: int,
        ) -> None:
        """
        Initializes a stationary Gaussian disturbance collection.

        Args:
            x: `Normal` initial-state distribution.
            v: `Normal` process distribution or a
               `StationaryNormalDisturbance`.
            w: `Normal` measurement distribution or a
               `StationaryNormalDisturbance`.
            T: Positive `int` time horizon.
        """
        if not isinstance(x, Normal):
            raise ValueError(
                "The initial state disturbance `x` must be a `Normal`."
            )

        if isinstance(v, Normal):
            v = StationaryNormalDisturbance(v, T)
        elif not isinstance(v, StationaryNormalDisturbance):
            raise ValueError(
                "The process disturbance `v` must be either a `Normal` "
                "or a `StationaryNormalDisturbance`."
            )

        if isinstance(w, Normal):
            w = StationaryNormalDisturbance(w, T)
        elif not isinstance(w, StationaryNormalDisturbance):
            raise ValueError(
                "The measurement disturbance `w` must be either a `Normal` "
                "or a `StationaryNormalDisturbance`."
            )

        StationaryDisturbancesXVW.__init__(self, x=x, v=v, w=w, T=T)

    @property
    def v_t(self) -> StationaryNormalDisturbance:
        """
        `StationaryNormalDisturbance`: The stationary normal process disturbance
        `v_t`.
        """
        return cast(StationaryNormalDisturbance, super().v_t)

    @property
    def w_t(self) -> StationaryNormalDisturbance:
        """
        `StationaryNormalDisturbance`: The stationary normal measurement
        disturbance `w_t`.
        """
        return cast(StationaryNormalDisturbance, super().w_t)

    @property
    def v(self) -> MultivariateNormal:
        """
        `MultivariateNormal`: The stationary normal process disturbance `v`.
        """
        return cast(MultivariateNormal, super().v)

    @property
    def w(self) -> MultivariateNormal:
        """
        `MultivariateNormal`: The stationary normal measurement disturbance `w`.
        """
        return cast(MultivariateNormal, super().w)

    def unpack_stationary(self) \
        -> tuple[MultivariateNormal, MultivariateNormal, MultivariateNormal]:
        """
        Return the stationary Gaussian distributions.

        Returns:
            disturbances: Tuple `(x, v, w)` with narrowed Gaussian types.
        """
        return (self.x, self.v, self.w)

    def __iter__(self) -> Iterator[MultivariateNormal]:
        """
        Iterate over the stationary Gaussian disturbances `(x, v, w)`.

        Returns:
            disturbances: Iterator over the `MultivariateNormal`
                          distributions `x`, `v`, and `w`.
        """
        return iter(self.unpack_stationary())


class ZeroMeanNormalDisturbancesXVW(NormalDisturbancesXVW):
    """
    Gaussian disturbance collection whose component distributions have zero
    mean.
    """

    def __init__(
            self,
            *,
            x: Optional[Normal] = None,
            v_t: Optional[Callable[[Timestep], Normal] | \
                          ZeroMeanNormalDisturbance] = None,
            w_t: Optional[Callable[[Timestep], Normal] | \
                          ZeroMeanNormalDisturbance] = None,
            T: int,
            x_cov: Optional[Matrix] = None,
            v_t_cov: Optional[Callable[[Timestep], Matrix]] = None,
            w_t_cov: Optional[Callable[[Timestep], Matrix]] = None,
        ) -> None:
        """
        Initializes a zero-mean Gaussian disturbance collection.

        Args:
            T: Positive `int` time horizon.

        Partially Required Args:
            x: Zero-mean `Normal` initial-state distribution.
            v_t: Process distributions, given as a callable or a
                 `ZeroMeanNormalDisturbance`.
            w_t: Measurement distributions, given as a callable or a
                 `ZeroMeanNormalDisturbance`.
            x_cov: Initial-state covariance used to construct `x`.
            v_t_cov: Callable returning the process covariance at each
                     timestep.
            w_t_cov: Callable returning the measurement covariance at each
                     timestep.
        """
        # Partially required arguments check
        if x is not None and x_cov is not None or \
           x is None and x_cov is None:
            raise ValueError(
                "Either `x` or `x_cov` must be provided for the initial "
                "state disturbance, but not both."
            )

        if v_t is not None and v_t_cov is not None or \
           v_t is None and v_t_cov is None:
            raise ValueError(
                "Either `v_t` or `v_t_cov` must be provided for the process "
                "disturbance, but not both."
            )

        if w_t is not None and w_t_cov is not None or \
           w_t is None and w_t_cov is None:
            raise ValueError(
                "Either `w_t` or `w_t_cov` must be provided for the "
                "measurement disturbance, but not both."
            )

        if not isinstance(x, Normal):
            x = StationaryZeroMeanNormalDisturbance(
                p_cov=x_cov, time_horizon=1, p=x
            ).p

        if not isinstance(v_t, ZeroMeanNormalDisturbance):
            v_t = ZeroMeanNormalDisturbance(
                p_t_cov=v_t_cov, time_horizon=T, p_t=v_t
            )

        if not isinstance(w_t, ZeroMeanNormalDisturbance):
            w_t = ZeroMeanNormalDisturbance(
                p_t_cov=w_t_cov, time_horizon=T, p_t=w_t
            )

        # Zero-mean assumption
        if not np.all(x.mean == 0):
            raise ValueError(
                "The initial state disturbance `x` must have zero mean."
            )

        if not isinstance(v_t, ZeroMeanNormalDisturbance) or \
           not isinstance(w_t, ZeroMeanNormalDisturbance):
            raise ValueError(
                "The process disturbance `v_t` and measurement disturbance "
                "`w_t` must be `ZeroMeanNormalDisturbance` instances."
            )
        super().__init__(x=x, v_t=v_t, w_t=w_t, T=T)

    @property
    def v_t(self) -> ZeroMeanNormalDisturbance:
        """
        `ZeroMeanNormalDisturbance`: The zero-mean normal process disturbance
        `v_t`.
        """
        return cast(ZeroMeanNormalDisturbance, super().v_t)

    @property
    def w_t(self) -> ZeroMeanNormalDisturbance:
        """
        `ZeroMeanNormalDisturbance`: The zero-mean normal measurement
        disturbance `w_t`.
        """
        return cast(ZeroMeanNormalDisturbance, super().w_t)


class StationaryZeroMeanNormalDisturbancesXVW(
        StationaryNormalDisturbancesXVW,
        ZeroMeanNormalDisturbancesXVW,
    ):
    """
    Zero-mean Gaussian disturbance collection with stationary process and
    measurement laws.
    """

    def __init__(
            self,
            *,
            x: Optional[Normal] = None,
            v: Optional[Normal | StationaryZeroMeanNormalDisturbance] = None,
            w: Optional[Normal | StationaryZeroMeanNormalDisturbance] = None,
            T: int,
            x_cov: Optional[Matrix] = None,
            v_cov: Optional[Matrix] = None,
            w_cov: Optional[Matrix] = None,
        ) -> None:
        """
        Initializes a stationary zero-mean Gaussian disturbance collection.

        Args:
            T: Positive `int` time horizon.

        Partially Required Args:
            x: Zero-mean `Normal` initial-state distribution.
            v: Zero-mean `Normal` process distribution or a
               `StationaryZeroMeanNormalDisturbance`.
            w: Zero-mean `Normal` measurement distribution or a
               `StationaryZeroMeanNormalDisturbance`.
            x_cov: Initial-state covariance used to construct `x`.
            v_cov: Process covariance used to construct `v`.
            w_cov: Measurement covariance used to construct `w`.
        """
        # Partially required arguments check
        if x is not None and x_cov is not None or \
           x is None and x_cov is None:
            raise ValueError(
                "Either `x` or `x_cov` must be provided for the initial "
                "state disturbance, but not both."
            )

        if v is not None and v_cov is not None or \
           v is None and v_cov is None:
            raise ValueError(
                "Either `v` or `v_cov` must be provided for the process "
                "disturbance, but not both."
            )

        if w is not None and w_cov is not None or \
           w is None and w_cov is None:
            raise ValueError(
                "Either `w` or `w_cov` must be provided for the measurement "
                "disturbance, but not both."
            )

        if not isinstance(x, Normal):
            x = StationaryZeroMeanNormalDisturbance(
                p_cov=x_cov, time_horizon=1, p=x
            ).p

        if not isinstance(v, StationaryZeroMeanNormalDisturbance):
            v = StationaryZeroMeanNormalDisturbance(
                p_cov=v_cov, time_horizon=T, p=v
            )

        if not isinstance(w, StationaryZeroMeanNormalDisturbance):
            w = StationaryZeroMeanNormalDisturbance(
                p_cov=w_cov, time_horizon=T, p=w
            )

        ZeroMeanNormalDisturbancesXVW.__init__(self, x=x, v_t=v, w_t=w, T=T)

    @property
    def v_t(self) -> StationaryZeroMeanNormalDisturbance:
        """
        `StationaryZeroMeanNormalDisturbance`: The stationary zero-mean normal
        process disturbance `v_t`.
        """
        return cast(StationaryZeroMeanNormalDisturbance, super().v_t)

    @property
    def w_t(self) -> StationaryZeroMeanNormalDisturbance:
        """
        `StationaryZeroMeanNormalDisturbance`: The stationary zero-mean normal
        measurement disturbance `w_t`.
        """
        return cast(StationaryZeroMeanNormalDisturbance, super().w_t)

    @classmethod
    @no_inheritance_classmethod
    def from_npz(
            cls,
            filename: str | Path,
        ) -> StationaryZeroMeanNormalDisturbancesXVW:
        """
        Load stationary zero-mean Gaussian disturbances from a NumPy archive.

        Args:
            filename: `str` or `Path` of the input `.npz` file.

        Returns:
            disturbances: Loaded `StationaryZeroMeanNormalDisturbancesXVW`
                          instance.
        """
        filename = Path(filename)
        if not filename.suffix == ".npz":
            raise ValueError("The input file must have a `.npz` extension.")
        if not filename.exists():
            raise FileNotFoundError(
                f"The input file {filename} does not exist."
            )
        data = np.load(filename, allow_pickle=True)
        if not all(key in data for key in ["x_cov", "v_cov", "w_cov", "T"]):
            raise ValueError(
                "The input file must contain the keys: `x_cov`, `v_cov`, "
                "`w_cov`, and `T`."
            )
        x_cov = data["x_cov"]
        v_cov = data["v_cov"]
        w_cov = data["w_cov"]
        T = int(data["T"])
        if not isinstance(x_cov, np.ndarray) or \
           not isinstance(v_cov, np.ndarray) or \
           not isinstance(w_cov, np.ndarray):
            raise ValueError(
                "The covariances must be NumPy arrays."
            )
        return StationaryZeroMeanNormalDisturbancesXVW(
            x_cov=x_cov, v_cov=v_cov, w_cov=w_cov, T=T
        )

    @no_inheritance_method
    def export_npz(
            self,
            filename: str | Path,
        ) -> None:
        """
        Export stationary zero-mean Gaussian disturbances to a NumPy archive.

        Args:
            filename: `str` or `Path` of the output `.npz` file.

        Note:
            The archive stores the covariances under `x_cov`, `v_cov`, and
            `w_cov`, together with the time horizon under `T`.
        """
        filename = Path(filename)
        if not filename.suffix == ".npz":
            raise ValueError("The output file must have a `.npz` extension.")

        # Save the disturbances to the file
        np.savez(
            filename,
            x_cov=self.x.cov,
            v_cov=self.v.cov,
            w_cov=self.w.cov,
            T=self.T
        )
