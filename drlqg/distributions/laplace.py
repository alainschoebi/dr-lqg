# Typing
from typing import Optional, overload, Literal

# NumPy
import numpy as np
from numpy.typing import NDArray

# SciPy
from scipy.stats import laplace

# DR-LQG
from drlqg.distributions.distribution import Distribution

# Utils
from alutils import Number

# Needs a thorough verification first (TODO)
class Laplace(Distribution[float]):
    @overload
    def __init__(
            self,
            loc: Number = 0,
            scale: Literal[None] = None,
            *,
            std: Literal[None] = None,
        ) -> None: ...

    @overload
    def __init__(
            self,
            loc: Number,
            scale: Number,
            *,
            std: Literal[None] = None,
        ) -> None: ...

    @overload
    def __init__(
            self,
            loc: Number,
            scale: Literal[None] = None,
            *,
            std: Number,
        ) -> None: ...

    def __init__(
            self,
            loc: Number = 0,
            scale: Optional[Number] = None,
            *,
            std: Optional[Number] = None,
        ) -> None:
        """
        Class for Laplace scalar distributions.

        The probability density function (PDF) is given by
            PDF(x) = 1 / (2 * scale) * exp(-abs(x - loc) / scale)

        The cumulative distribution function (CDF) is given by
            CDF(x) =
                0.5 + 0.5 * sign(x - loc) * (1 - exp(-abs(x - loc) / scale))

        Optional Parameters
        ----------
        loc:   `Number`
               the mean of the distribution. Default is `0`.
        scale: `Number`
               the scale parameter of the distribution. Default is `1`.
        std:   `Number`
               the standard deviation of the distribution.
        """
        super().__init__()

        # Default parameters
        if scale is None and std is None:
            scale = 1.

        # Validate parameters
        if scale is not None and std is not None:
            raise ValueError(
                "The parameters `scale` and `std` cannot both be provided."
            )

        if std is not None:
            if not isinstance(std, Number):
                raise TypeError(
                    "The standard deviation `std` must be a scalar."
                )
            if std <= 0:
                raise ValueError(
                    "The standard deviation `std` must be strictly positive."
                )
            scale = std / np.sqrt(2)

        if not isinstance(loc, Number) or not isinstance(scale, Number):
            raise TypeError(
                "The parameters `loc` and `scale` must both be scalars."
            )

        if scale <= 0:
            raise ValueError(
                "The scale parameter `scale` must be strictly positive."
            )

        # Set attributes
        self.__loc, self.__scale = float(loc), float(scale)

    # Sample
    def _sample_n(self, n: int | np.integer) -> NDArray:
        u = np.random.random_sample(n) # (n,)
        return self.loc - \
            self.scale * np.sign(u - 0.5) * np.log(1 - 2 * abs(u - 0.5))

    # Probability density function (PDF)
    def pdf(self, x: float) -> float:
        p_test = laplace(loc=self.loc, scale=self.scale).pdf(x)
        probability = \
            1 / (2 * self.scale) * np.exp(-abs(x - self.loc) / self.scale)
        assert abs(probability - p_test) < 1e-7
        return probability

    @property
    def loc(self) -> float:
        return self.__loc

    @property
    def scale(self) -> float:
        return self.__scale

    @property
    def mean(self) -> float:
        return self.loc

    @property
    def mode(self) -> float:
        return self.loc

    @property
    def cov(self) -> float:
        return 2 * self.scale**2

    # String representation
    def __repr__(self):
        return self.__str__()

    def __str__(self):
        return f"Laplace(loc={self.loc}, scale={self.scale})"
