from __future__ import annotations

# Typing
from typing import Any, overload, cast, TypeVar, Generic, Type, Callable, \
    ClassVar

# NumPy
import numpy as np
from numpy.typing import NDArray

# Python
from abc import abstractmethod, ABC

# Utils
from alutils import Number

# Logging
from alutils import get_logger
logger = get_logger(__name__)

T = TypeVar("T", float, np.ndarray)

class Distribution(ABC, Generic[T]):
    """
    Abstract class for probability measures on R^d.
    """

    # Constructor
    def __init__(self):
        self.__dim: int | None = None  # Dimension of the distribution

    # Dimension computation
    def _compute_dimension(self) -> int:
        sample = self.sample()
        self.__dim = len(sample) if isinstance(sample, np.ndarray) else 0
        return self.__dim

    # Methods
    @overload
    def sample(self) -> T: ...

    @overload
    def sample(self, shape: None) -> T: ...

    @overload
    def sample(self, shape: int) -> NDArray: ...

    @overload
    def sample(self, shape: tuple[int, ...]) -> NDArray: ...

    def sample(
        self, shape: None | int | tuple[int, ...] = None
    ) -> NDArray | float:
        """
        Sample a single or a batch of samples from the distribution.

        Input
        - shape: `None` or `int` or `tuple[int, ...]` the shape of the sample.

        Output
        - sample: `NDArray(shape, n)`, `NDArray(shape,)`, `NDArray(n)`, `float`
                  the samples.
        """
        if shape is None:
            sample = self._sample_n(1)[0]
            if isinstance(sample, Number):
                return float(sample)
            return sample
        if isinstance(shape, int):
            return self._sample_n(shape)
        if isinstance(shape, tuple):
            return self._sample_n(np.prod(shape)) \
                .reshape(shape + (self.dim,) * (not self.scalar))

        raise ValueError(
            "Shape must be either be an integer, a tuple of integers or `None`."
        )

    @abstractmethod
    def _sample_n(self, n: int | np.integer) -> NDArray:
        pass

    # Properties
    @property
    def dim(self) -> int:
        """
        `int`: dimension d, where d is such that each samples lies in R^d.
        The dimension is defined to be `0` if the distribution is scalar.
        """
        if not hasattr(self, "_Distribution__dim"):
            raise ValueError(
                "Constructor of the Distribution class has not been called."
            )

        if self.__dim is None : self._compute_dimension() # set self.__dim
        return cast(int, self.__dim)

    @property
    def d(self) -> int:
        """
        `int`: dimension d, where d is such that each samples lies in R^d.
        The dimension is defined to be `0` if the distribution is scalar.

        Alias for `dim`.
        """
        return self.dim

    @property
    def scalar(self) -> bool:
        """`bool`: `True` if the distribution is scalar, `False` otherwise."""
        return self.dim == 0

    # Abstract properties (not mandatory to implement though)
    @property
    def mean(self) -> T:
        """
        `NDArray(n,)`, `float`: the mean of the distribution.
        """
        raise NotImplementedError(
            f"Mean computation not implemented for class " + \
            f"{self.__class__.__name__}."
        )

    @property
    def mode(self) -> T:
        """
        `NDArray(n,)`, `float`: the mode of the distribution.
        """
        raise NotImplementedError(
            f"Mode computation not implemented for class " + \
            f"{self.__class__.__name__}."
        )

    @property
    def cov(self) -> T:
        """
        `NDArray(n, n)`, `float`: the covariance matrix of the distribution.
        """
        raise NotImplementedError(
            f"Covariance computation `cov` not implemented for class " + \
            f"{self.__class__.__name__}."
        )

    @property
    def second_moment(self) -> T:
        """
        `NDArray(n, n)`, `float`: the second moment of the distribution.
        This is defined as `E[x @ x.T]` where `x` is a random variable
        distributed according to the distribution.
        """
        if isinstance(self.cov, (int, float)):
            return self.cov + self.mean**2
        elif isinstance(self.cov, np.ndarray):
            return self.cov + np.outer(self.mean, self.mean)
        else:
            raise ValueError("This error should not be raised.")

    @property
    def std(self) -> float:
        """
        `float`: the standard deviation of the distribution if the distribution
        is scalar or 1-dimensional. Recall that `std = sqrt(var)`.
        """
        if not self.scalar and not self.dim == 1:
            raise ValueError(
                "Standard deviation is only defined for scalar or " +
                "1-dimensional distributions."
            )
        std = np.sqrt(self.cov)
        return float(std) if self.scalar else std.item()

    # Operators
    def __matmul__(self, other: Any):
        # Note: if a `NotImplementedError` were raised, the operator mehthod of
        #       the other class will be called, which we want to avoid.
        raise TypeError(
            f"Matrix multiplication `@` is not supported between classes: " +
            f"{self.__class__.__name__} and {other.__class__.__name__}."
        )

    def __rmatmul__(self, other: Any):
        raise TypeError(
            f"Matrix multiplication `@` is not supported between classes: " +
            f"{self.__class__.__name__} and {other.__class__.__name__}."
        )

    # Representations
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(?)"

    def __str__(self):
        return self.__repr__()

    def latex(self, decimals: int = 2, max_dim: int = 3) -> str:
        """
        `str`: LaTeX representation of the distribution.
        """
        return r"$\text{" + f"{self.__class__.__name__}(?)" + r"}$"

    # To NDArray distribution
    def to_ndarray_distribution(self, *, ndarray_ok: bool = False) \
        -> Distribution[np.ndarray]:
        """
        Convert the scalar distribution to a multivariate `Distribution`
        with a NumPy arrays as parameters.

        Returns
        - distribution: `Distribution` multivariate distribution.
        """
        raise NotImplementedError(
            f"Conversion to multivariate `Distribution` not implemented for " +
            f"class {self.__class__.__name__}."
        )

    # Wasserstein distance
    # Registry for Wasserstein distance implementations
    _wasserstein_registry: ClassVar[
        dict[tuple[Type[Distribution], Type[Distribution]],
             Callable[[Distribution, Distribution], float]]
    ] = {}

    # Decorator to register Wasserstein distance implementations
    @classmethod
    def _register_wasserstein_distance(
        cls,
        other: Type[Distribution],
    ) -> Callable[
        [Callable[[Distribution, Distribution], float]],
        Callable[[Distribution, Distribution], float]
    ]:
        """
        Decorator to register a Wasserstein distance implementation .
        """
        def decorator(
            func: Callable[[Distribution, Distribution], float]
        ) -> Callable[[Distribution, Distribution], float]:

            # Save in the registry
            key = (cls, other)
            if key in Distribution._wasserstein_registry:
                raise ValueError(
                    f"Wasserstein distance between {cls.__name__} and " +
                    f"{other.__name__} is already registered."
                )
            Distribution._wasserstein_registry[(cls, other)] = func

            # Wrap function with an additional warning
            def wrapper(
                mu: Distribution,
                nu: Distribution
            ) -> float:
                logger.warning(
                    f"Wasserstein distance between {cls.__name__} and "
                    f"{other.__name__} should be used through the "
                    f"`Distribution.wasserstein_distance` method. Do not use "
                    f"the function {func.__name__} directly."
                )
                return func(mu, nu)
            return wrapper
        return decorator

    @staticmethod
    def wasserstein_distance(mu: Distribution, nu: Distribution) -> float:
        """
        Compute the Wasserstein distance between two distributions.

        Parameters
        ----------
        mu: `Distribution`
            first distribution.
        nu: `Distribution`
            second distribution.

        Returns
        -------
        distance: `float`
            Wasserstein distance between the two distributions.
        """
        distances = []

        key = (type(mu), type(nu))
        if key in Distribution._wasserstein_registry:
            distances.append(
                Distribution._wasserstein_registry[key](mu, nu)
            )

        if not type(mu) == type(nu):
            key = (type(nu), type(mu))
            if key in Distribution._wasserstein_registry:
                distances.append(
                    Distribution._wasserstein_registry[key](nu, mu)
                )

            if len(distances) == 2:
                if abs(distances[0] - distances[1]) > 1e-7:
                    raise ValueError(
                        "Wasserstein distance implementations for " +
                        f"{mu.__class__.__name__} and " +
                        f"{nu.__class__.__name__} do not agree."
                    )

        if len(distances) == 0:
            raise NotImplementedError(
                f"Wasserstein distance is not implemented for " +
                f"distributions of type {mu.__class__.__name__} and " +
                f"{nu.__class__.__name__}."
            )

        return distances[0]

    # Numerical Wasserstein distance in a 1D case
    @staticmethod
    def wasserstein_distance_numerical_1d(
        mu: Distribution[float],
        nu: Distribution[float],
        n_samples: int = int(1e6)
    ) -> float:
        """
        Compute an approximate Wasserstein distance between two 1D distributions
        using Monte-Carlo sampling.

        Inputs
        - mu: `Distribution[float]` first scalar distribution.
        - nu: `Distribution[float]` second scalar distribution.
        - n_samples: `int` number of samples to use for the approximation.

        Returns
        - distance: `float` approximate Wasserstein distance between the two
                    distributions.
        """
        if not mu.scalar or not nu.scalar:
            raise ValueError(
                "Both distributions must be scalar for numerical " +
                "Wasserstein distance computation in 1D."
            )

        x_samples = mu.sample(n_samples) # (N,)
        y_samples = nu.sample(n_samples) # (N,)

        x_sorted = np.sort(x_samples)
        y_sorted = np.sort(y_samples)

        dist = np.sqrt(np.mean((x_sorted - y_sorted)**2))
        return dist
