# Typing
from typing import Optional, overload, Literal

# NumPy
import numpy as np
from numpy.typing import NDArray

# DR-LQG
from drlqg.distributions.distribution import Distribution

# Utils
from alutils import Number

class Uniform(Distribution[float]):
    @overload
    def __init__(
            self,
            a: Literal[None] = None,
            b: Literal[None] = None,
            *,
            loc: Literal[None] = None,
            width: Literal[None] = None,
        ) -> None: ...

    @overload
    def __init__(
            self,
            a: Number,
            b: Number,
            *,
            loc: Literal[None] = None,
            width: Literal[None] = None,
        ) -> None: ...

    @overload
    def __init__(
            self,
            a: Literal[None] = None,
            b: Literal[None] = None,
            *,
            loc: Number,
            width: Number,
        ) -> None: ...

    def __init__(
            self,
            a: Optional[Number] = None,
            b: Optional[Number] = None,
            *,
            loc: Optional[Number] = None,
            width: Optional[Number] = None,
        ) -> None:
        """
        Class for uniform scalar distributions.

        Optional Parameters
        ----------
        a: `Number`
            the lower bound of the distribution. Default is `0`.
        b: `Number`
            the upper bound of the distribution. Default is `1`.
        loc: `Number`
            the center of the distribution.
        width: `Number`
            the width of the distribution.
        """
        super().__init__()

        # Default values
        if all(x is None for x in [a, b, loc, width]):
            a, b = 0, 1

        # Verify inputs
        if not (
            (a is not None and b is not None and loc is None and width is None)\
            or
            (a is None and b is None and loc is not None and width is not None)\
            ):
            raise ValueError(
                "Either `a` and `b`, or `loc` and `width` must be provided."
            )

        # Transform loc and width to a and b
        if loc is not None and width is not None:
            if not isinstance(loc, Number) or not isinstance(width, Number):
                raise TypeError(
                    "The center `loc` and width `width` must both be scalars."
                )
            if width < 0:
                raise ValueError("The width `width` must be nonnegative.")
            a = loc - width / 2
            b = loc + width / 2

        if not isinstance(a, Number) or not isinstance(b, Number):
            raise TypeError(
                "The lower and upper bounds `a` and `b` must both be scalars."
            )
        if not a <= b:
            raise ValueError(
                "The lower bound `a` must be less than or equal to the upper "
                "bound `b`."
            )

        # Set attributes
        self.__a, self.__b = float(a), float(b)

    # Sample
    def _sample_n(self, n: int | np.integer) -> NDArray:
            return self.a + np.random.random_sample(n) * (self.b - self.a)

    # Probability density function (PDF)
    def pdf(self, x: float) -> float:
        if x < self.a or x > self.b:
            return 0
        else:
            return 1 / (self.b - self.a)

    # Properties
    @property
    def a(self) -> float:
        return self.__a

    @property
    def b(self) -> float:
        return self.__b

    @property
    def loc(self) -> float:
        return (self.a + self.b) / 2

    @property
    def width(self) -> float:
        return self.b - self.a

    @property
    def mean(self) -> float:
        return self.loc

    @property
    def mode(self) -> float:
        return self.loc

    @property
    def cov(self) -> float:
        return (self.b - self.a) ** 2 / 12

    # String representation
    def __repr__(self):
        return self.__str__()

    def __str__(self):
        return f"Uniform(a={self.a}, b={self.b})"

    def latex(self, decimals: int = 2, max_dim: int = 3) -> str:
        """
        LaTeX representation `str` of the distribution.
        """
        return r"$\mathcal{U}\big(" + f"{self.a:.{decimals}f}, " + \
                f"{self.b:.{decimals}f}" + r"\big)$"
