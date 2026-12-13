# Typing
from typing import Optional, Callable, cast, Iterator

# NumPy
import numpy as np
from numpy.typing import NDArray

# DR-LQG
from drlqg import Timestep, TimeHorizon, Matrix, Vector
from drlqg.distributions import Distribution, Normal, MultivariateNormal
from drlqg.utils import finite_horizon_only, time_bounded, \
    validate_time_horizon

# Utils
from alutils import get_logger
logger = get_logger(__name__)


class Disturbance:
    """
    Time-varying sequence of distributions over a finite or infinite horizon.
    """

    def __init__(
            self,
            p_t: Callable[[Timestep], Distribution],
            time_horizon: TimeHorizon,
        ) -> None:
        """
        Initializes a time-varying disturbance.

        Args:
            p_t: Callable returning the distribution at timestep `t`.
            time_horizon: Positive finite `int` horizon or `np.inf`.
        """

        # Time horizon
        self.__time_horizon = validate_time_horizon(time_horizon)

        # Distributions p_t
        if not isinstance(p_t, Callable) or \
           not all(isinstance(p_t(t), Distribution) \
               for t in range(self._T_test())):
            raise ValueError(
                "The argument `p_t` must be a callable that returns "
                "a `Distribution` for all timesteps `t`."
            )
        self.__p_t = lambda t: p_t(t).to_ndarray_distribution(ndarray_ok=True)

    @property
    def time_horizon(self) -> TimeHorizon:
        """
        `int` or `np.inf`: The time horizon of the disturbance.
        """
        return self.__time_horizon

    def _T_test(self, time_horizon: Optional[TimeHorizon] = None) -> int:
        """
        Return the number of timesteps used for validation.

        Optional Args:
            time_horizon: Horizon to evaluate instead of `self.time_horizon`.

        Returns:
            T_test: Finite validation horizon.

        Note:
            Infinite-horizon disturbances are validated over 100 timesteps.
        """
        if time_horizon is None:
            time_horizon = self.time_horizon
        return int(time_horizon) if not np.isinf(time_horizon) else 100

    @property
    def dim(self) -> int:
        """
        `int`: The dimension of the distribution at timestep zero.
        """
        return self(0).dim

    @property
    @finite_horizon_only
    def T(self) -> int:
        """
        `int`: The finite time horizon of the disturbance.

        Raises:
            ValueError: If the disturbance has an infinite horizon.
        """
        return int(self.time_horizon)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(T={self.time_horizon})"

    def __str__(self) -> str:
        return self.__repr__()

    def __len__(self) -> int:
        """
        `int`: Finite time horizon `T`.

        Raises:
            ValueError: If the disturbance has an infinite horizon.
        """
        return self.T

    @time_bounded("T-1")
    def __call__(self, t: Timestep) -> Distribution[np.ndarray]:
        """
        `Distribution`: the Gaussian distribution at timestep `t`.
        """
        return self.__p_t(t)

    def __getitem__(self, t: Timestep) -> Distribution[np.ndarray]:
        """
        `Distribution`: the Gaussian distribution at timestep `t`.
        """
        return self(t)

    @finite_horizon_only
    def __iter__(self) -> Iterator[Distribution[np.ndarray]]:
        """
        Iterate over the distributions in a finite-horizon disturbance.
        """
        return (self(t) for t in range(self.T))

    @finite_horizon_only
    def mean_array(self) -> NDArray:
        """
        `NDArray(T, d)`: disturbance means stacked over the finite horizon.
        """
        locs = np.array([self(t).mean for t in range(self.T)])
        try:
            return np.array(locs)
        except ValueError:
            raise ValueError(
                "Cannot create mean vector array from disturbances "
                "`p_t` because the disturbances change dimensions over time."
            )

    @finite_horizon_only
    def cov_array(self) -> NDArray:
        """
        `NDArray(T, d, d)`: disturbance covariances stacked over the finite
        horizon.
        """
        covs = np.array([self(t).cov for t in range(self.T)])
        try:
            return np.array(covs)
        except ValueError:
            raise ValueError(
                "Cannot create covariance array from disturbances "
                "`p_t` because the disturbances change dimensions over time."
            )


class NormalDisturbance(Disturbance):
    """
    Time-varying sequence of Gaussian distributions.
    """

    def __init__(
            self,
            p_t: Optional[Callable[[Timestep], Normal]] = None,
            time_horizon: Optional[TimeHorizon] = None,
            *,
            p_t_loc: Optional[Callable[[Timestep], Vector]] = None,
            p_t_cov: Optional[Callable[[Timestep], Matrix]] = None,
        ) -> None:
        """
        Initializes a time-varying Gaussian disturbance.

        Args:
            time_horizon: Positive finite `int` horizon or `np.inf`.

        Partially Required Args:
            p_t: Callable returning a `Normal` distribution at timestep `t`.
            p_t_loc: Callable returning the scalar or vector mean at timestep
                     `t`.
            p_t_cov: Callable returning the scalar or matrix covariance at
                     timestep `t`.
        """
        if time_horizon is None:
            raise ValueError("The `time_horizon` argument must be provided.")

        if p_t is not None and (p_t_loc is not None or p_t_cov is not None) or \
           p_t is None and (p_t_loc is None or p_t_cov is None):
            raise ValueError(
                "Either `p_t` or both `p_t_loc` and `p_t_cov` must be provided."
            )

        # Build Normal distributions from locations and covariances
        if p_t is None:
            if not isinstance(p_t_loc, Callable) or \
               not all(isinstance(p_t_loc(t), (int, float, np.ndarray)) \
                   for t in range(self._T_test(time_horizon))):
                raise ValueError(
                    "The argument `p_t_loc` must be a callable that "
                    "returns a scalar or a NumPy array for all timesteps `t`."
                )
            if not isinstance(p_t_cov, Callable) or \
               not all(isinstance(p_t_cov(t), (int, float, np.ndarray)) \
                   for t in range(self._T_test(time_horizon))):
                raise ValueError(
                    "The argument `p_t_cov` must be a callable that "
                    "returns a scalar or a NumPy array for all timesteps `t`."
                )

            if isinstance(p_t_loc(0), (int, float)) and \
               isinstance(p_t_cov(0), (int, float)):
                p_t = lambda t: Normal(
                    loc=np.array([p_t_loc(t)]),
                    cov=np.array([[p_t_cov(t)]])
                )
            elif isinstance(p_t_loc(0), np.ndarray) and \
                 isinstance(p_t_cov(0), np.ndarray):

                # Note: might lead to errors if p_t_cov(t) is not a NumPy array
                #       for all timesteps t.
                if not len(p_t_loc(0)) == p_t_cov(0).shape[0]: # type: ignore
                    raise ValueError(
                        "The location and covariance arrays must have "
                        "matching dimensions."
                    )
                p_t = lambda t: Normal(
                    loc=cast(np.ndarray, p_t_loc(t)),
                    cov=cast(np.ndarray, p_t_cov(t))
                )

            else:
                raise ValueError(
                    "The arguments `p_t_loc` and `p_t_cov` must either both "
                    "be scalars or both be NumPy arrays."
                )

        super().__init__(
            p_t=p_t,
            time_horizon=time_horizon,
        )

        # Normal distribution verification
        if not all(isinstance(p_t(t), Normal) for t in range(self._T_test())):
            raise ValueError(
                "The argument `p_t` must be a callable that returns "
                "a `Normal` distribution for all timesteps `t`."
            )

    @time_bounded("T-1")
    def __call__(self, t: Timestep) -> MultivariateNormal:
        """
        `MultivariateNormal`: the Gaussian distribution at timestep `t`.
        """
        return cast(MultivariateNormal, super().__call__(t))

    def __getitem__(self, t: Timestep) -> MultivariateNormal:
        """
        `MultivariateNormal`: the Gaussian distribution at timestep `t`.
        """
        return cast(MultivariateNormal, super().__getitem__(t))

    @finite_horizon_only
    def __iter__(self) -> Iterator[MultivariateNormal]:
        """
        Iterate over the Gaussian distributions in a finite-horizon disturbance.
        """
        return (self(t) for t in range(self.T))

class StationaryDisturbance(Disturbance):
    """
    Disturbance with the same distribution at every timestep.
    """

    def __init__(
            self,
            p: Distribution,
            time_horizon: TimeHorizon,
        ) -> None:
        """
        Initializes a stationary disturbance.

        Args:
            p: Stationary `Distribution`.
            time_horizon: Positive finite `int` horizon or `np.inf`.
        """
        super().__init__(
            p_t=lambda t: p,
            time_horizon=time_horizon,
        )

    @property
    def p(self) -> Distribution[np.ndarray]:
        """
        `Distribution`: The stationary disturbance `p`.
        """
        return self(0)

class StationaryNormalDisturbance(
    StationaryDisturbance,
    NormalDisturbance,
):
    """
    Stationary Gaussian disturbance.

    Assumptions:
        1. `p_t(t) = p` for every timestep `t`.
        2. The stationary distribution `p` is `Normal`.
    """

    def __init__(
            self,
            p: Optional[Normal] = None,
            time_horizon: Optional[TimeHorizon] = None,
            *,
            p_loc: Optional[Vector] = None,
            p_cov: Optional[Matrix] = None,
        ) -> None:
        """
        Initializes a stationary Gaussian disturbance.

        Args:
            time_horizon: Positive finite `int` horizon or `np.inf`.

        Partially Required Args:
            p: Stationary `Normal` distribution.
            p_loc: Scalar or vector mean used to construct `p`.
            p_cov: Scalar or matrix covariance used to construct `p`.
        """
        if time_horizon is None:
            raise ValueError("The `time_horizon` argument must be provided.")

        if p is not None and (p_loc is not None or p_cov is not None) or \
           p is None and (p_loc is None or p_cov is None):
            raise ValueError(
                "Either `p` or both `p_loc` and `p_cov` must be provided."
            )

        # Build Normal distribution from location and covariance
        if p is None:
            if not isinstance(p_loc, (int, float, np.ndarray)):
                raise ValueError(
                    "The argument `p_loc` must be a scalar or a NumPy array."
                )
            if not isinstance(p_cov, (int, float, np.ndarray)):
                raise ValueError(
                    "The argument `p_cov` must be a scalar or a NumPy array."
                )

            if isinstance(p_loc, (int, float)) and \
                isinstance(p_cov, (int, float)):
                p = Normal(p_loc, p_cov).to_ndarray_distribution()
            elif isinstance(p_loc, np.ndarray) and \
                 isinstance(p_cov, np.ndarray):

                if not len(p_loc) == p_cov.shape[0]:
                    raise ValueError(
                        "The location and covariance arguments must have "
                        "matching dimensions."
                    )
                p = Normal(p_loc, p_cov)

            else:
                raise ValueError(
                    "The arguments `p_loc` and `p_cov` must either both "
                    "be scalars or both be NumPy arrays."
                )

        if not isinstance(p, Normal):
            raise ValueError(
                "The stationary disturbance `p` must be a `Normal`."
            )

        StationaryDisturbance.__init__(
            self,
            p=p,
            time_horizon=time_horizon,
        )

    @property
    def p(self) -> MultivariateNormal:
        """
        `MultivariateNormal`: The stationary disturbance `p`.
        """
        return cast(MultivariateNormal, super().p)


class ZeroMeanNormalDisturbance(NormalDisturbance):
    """
    Time-varying sequence of zero-mean Gaussian distributions.
    """

    def __init__(
            self,
            p_t_cov: Optional[Callable[[Timestep], Matrix]] = None,
            time_horizon: Optional[TimeHorizon] = None,
            *,
            p_t: Optional[Callable[[Timestep], Normal]] = None,
        ) -> None:
        """
        Initializes a time-varying zero-mean Gaussian disturbance.

        Args:
            time_horizon: Positive finite `int` horizon or `np.inf`.

        Partially Required Args:
            p_t_cov: Callable returning the scalar or matrix covariance at
                     timestep `t`.
            p_t: Callable returning a zero-mean `Normal` distribution at
                 timestep `t`.
        """
        if time_horizon is None:
            raise ValueError("The `time_horizon` argument must be provided.")

        if p_t is not None and p_t_cov is not None or \
           p_t is None and p_t_cov is None:
            raise ValueError(
                "Either `p_t` or `p_t_cov` must be provided, not both."
            )

        # Build zero-mean Normal distributions from covariances
        if p_t_cov is not None:
            if not isinstance(p_t_cov, Callable) or \
               not all(isinstance(p_t_cov(t), (int, float, np.ndarray)) \
                   for t in range(self._T_test(time_horizon))):
                raise ValueError(
                    "The argument `p_t_cov` must be a callable that "
                    "returns a scalar or a NumPy array for all timesteps `t`."
                )

            if isinstance(p_t_cov(0), (int, float)):
                p_t = lambda t: Normal(
                    loc=np.zeros(1),
                    cov=np.array([[p_t_cov(t)]])
                )
            else:
                # Note: might lead to errors if p_t_cov(t) is not a NumPy array
                #       for all timesteps t.
                p_t = lambda t: Normal(
                    loc=np.zeros(cast(np.ndarray, p_t_cov(t)).shape[0]),
                    cov=cast(np.ndarray, p_t_cov(t))
                )

        super().__init__(
            p_t=cast(Callable[[Timestep], Normal], p_t),
            time_horizon=time_horizon,
        )

        # Verify zero-mean assumption
        if not all(np.all(self(t).mean == 0) for t in range(self._T_test())):
            raise ValueError(
                "The disturbance `p_t` must have zero mean for all timesteps "
                "`t`."
            )


class StationaryZeroMeanNormalDisturbance(
        ZeroMeanNormalDisturbance,
        StationaryNormalDisturbance,
    ):
    """
    Stationary zero-mean Gaussian disturbance.
    """

    def __init__(
            self,
            p_cov: Optional[Matrix] = None,
            time_horizon: Optional[TimeHorizon] = None,
            *,
            p: Optional[Normal] = None,
        ) -> None:
        """
        Initializes a stationary zero-mean Gaussian disturbance.

        Args:
            time_horizon: Positive finite `int` horizon or `np.inf`.

        Partially Required Args:
            p_cov: Scalar or matrix covariance used to construct `p`.
            p: Stationary zero-mean `Normal` distribution.
        """

        if time_horizon is None:
            raise ValueError("The `time_horizon` argument must be provided.")

        if p is not None and p_cov is not None or \
           p is None and p_cov is None:
            raise ValueError(
                "Either `p` or `p_cov` must be provided, not both."
            )

        # Build zero-mean Normal distributions from covariances
        if p_cov is not None:
            if isinstance(p_cov, (int, float)):
                p = Normal(loc=np.zeros(1), cov=np.array([[p_cov]]))
            elif isinstance(p_cov, np.ndarray):
                p = Normal(loc=np.zeros(p_cov.shape[0]), cov=p_cov)
            else:
                raise ValueError(
                    "The disturbance `p_cov` must be a scalar or a NumPy array."
                )
        elif not isinstance(p, Normal):
            raise ValueError(
                "The disturbance `p` must be a `Normal` distribution."
            )

        StationaryNormalDisturbance.__init__(
            self,
            p=p,
            time_horizon=time_horizon,
        )

        # Verify zero-mean assumption
        if not np.all(self.p.mean == 0):
            raise ValueError(
                "The stationary disturbance `p` must have zero mean."
            )
