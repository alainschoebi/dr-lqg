from __future__ import annotations

# Typing
from typing import TypeVar, cast

# NumPy
import numpy as np
from numpy.typing import NDArray

# DR-LQG
from drlqg.distributions.normal import Normal

# Utils
from alutils import Number
from alutils.plotly import array_to_latex

T = TypeVar("T", float, np.ndarray)

class Dirac(Normal[T]):

    # Constructor
    def __init__(self, loc: T = 0):
        """
        Inputs
        - loc: `NDArray(d,)` or `float` the location of the Dirac delta.
        """

        if isinstance(loc, np.ndarray):
            if loc.ndim > 1:
                raise ValueError(
                    "The argument `loc` must be a scalar or a one " + \
                     "dimensional NumPy array."
                )
            n = loc.shape[0]
            super().__init__(loc, np.zeros((n, n), dtype=loc.dtype))
        elif isinstance(loc, Number):
            super().__init__(loc, cast(T, 0))
        else:
            raise ValueError(
                "The argument `loc` must be a scalar or a one dimensional" + \
                "NumPy array."
            )

    # Sample
    def _sample_n(self, n: int | np.integer) -> NDArray:
        return np.array([self.loc]*n)

    # String representation
    def __repr__(self):
        return self.__str__()

    def __str__(self):
        return f"Dirac(loc={self.loc})"

    def latex(self, decimals: int = 2, max_dim: int = 3) -> str:
        """
        LaTeX representation `str` of the distribution.
        """
        if self.scalar:
            return r"$\delta\big(" + f"{self.loc:.{decimals}f}" + r"\big)$"

        loc = cast(np.ndarray, self.loc)
        if self.dim == 1:
            return r"$\delta\big(" + f"{loc[0]:.{decimals}f}" + r"\big)$"

        if self.dim > max_dim:
            return r"$\delta\big(\text{" + f"{self.dim}-dimensional" + \
                   r"}\big)$"

        return r"$\delta\left(" + \
               array_to_latex(loc, decimals=decimals)[1:-1] + \
               r"\right)$"

    def to_ndarray_distribution(self, *, ndarray_ok: bool = False) \
        -> Dirac[np.ndarray]:
        """
        Convert the scalar distribution to a multivariate `Dirac` distribution
        with a NumPy array for `loc`.

        Returns
        - dirac: `Dirac` multivariate distribution.
        """
        if not ndarray_ok and not self.scalar:
            raise ValueError(
                "The distribution is already a multivariate Dirac " + \
                "distribution. No conversion needed. Set `ndarray_ok=True` " + \
                "to silence this error."
            )

        if not self.scalar:
            return cast(Dirac[np.ndarray], self)

        return Dirac[np.ndarray](loc=np.array([self.loc]))
