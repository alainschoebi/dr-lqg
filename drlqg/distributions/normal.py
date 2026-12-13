from __future__ import annotations

# Typing
from typing import TypeVar, overload, cast

# NumPy
import numpy as np
from numpy.typing import NDArray

# Python
from pathlib import Path

# YAML
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap

# SciPy
from scipy.linalg import sqrtm

# DR-LQG
from drlqg.distributions.distribution import Distribution
from drlqg.utils.decorators import no_inheritance_method, \
    no_inheritance_classmethod

# Utils
from alutils.plotly import array_to_latex

T = TypeVar("T", float, np.ndarray)

class Normal(Distribution[T]):
    def __init__(self, loc: T | None = None, cov: T = 1) -> None:
        """
        Base class for Normal distributions.

        Inputs
        - loc: `float` or `NDArray(d,)` the mean of the distribution.
        - cov: `float` or `NDArray(d, d)` the covariance of the distribution.
        """
        super().__init__()

        type_error = TypeError(
            "The arguments `loc` and `cov` must both either be scalars or " +
            "NumPy arrays."
        )

        # Scalar
        if isinstance(cov, (int, float)):
            if loc is None:
                loc = cast(T, 0)
            if not isinstance(loc, (int, float)):
                raise type_error
            if not cov >= 0:
                raise ValueError(
                    "The covariance must be a non-negative scalar."
                )
            self.__loc = float(loc)
            self.__cov = float(cov)

        # Multivariate
        elif isinstance(cov, np.ndarray):
            if loc is None:
                loc = np.zeros(cov.shape[0])
            if not isinstance(loc, np.ndarray):
                raise type_error
            d = len(loc)
            if not loc.shape == (d,) or not cov.shape == (d, d):
                raise ValueError(
                    "The arguments `loc` and `cov` must have matching " +
                    "shapes, such as (d,) and (d, d) respectively."
                )
            if not np.allclose(cov, cov.T) or \
                  not np.all(np.linalg.eigvals(cov) >= 0):
                raise ValueError(
                    "The covariance matrix must be symmetric and positive " + \
                    "semi-definite."
                )
            self.__loc, self.__cov = loc.copy(), cov.copy()
            self.__loc.flags.writeable = False
            self.__cov.flags.writeable = False

        else:
            raise type_error

    # Sample
    def _sample_n(self, n: int | np.integer) -> NDArray:
        if isinstance(self.loc, (int, float)):
            return np.random.normal(self.loc, np.sqrt(self.cov), (n,))
        else:
            return np.random.multivariate_normal(self.loc, self.cov, (n,))

    # Probability density function (PDF)
    def pdf(self, x: float) -> float:
        if not self.scalar:
            raise NotImplementedError(
                "PDF is only implemented for scalar Normal distributions."
            )
        cst = (1 / np.sqrt(2 * np.pi * self.cov))
        exponent = -0.5 * ((x - self.loc) ** 2) / self.cov
        return float(cst * np.exp(exponent))

    @overload
    @staticmethod
    def random(
        dim: None = None, *, zero_mean: bool = ...,
    ) -> Normal[float]: ...

    @overload
    @staticmethod
    def random(
        dim: int, *, zero_mean: bool = ...,
    ) -> Normal[np.ndarray]: ...

    @staticmethod
    def random(
        dim: int | None = None, *, zero_mean: bool = False,
    ) -> Normal[np.ndarray] | Normal[float]:
        """
        Create a random Normal distribution.

        Inputs
        - dim: `int` the dimension of the distribution.
        - loc: `T` or `None` the mean of the distribution.
        - cov: `T` or `None` the covariance of the distribution.

        Returns
        - normal: `Normal` distribution with random parameters.
        """

        # Scalar
        if dim is None:
            return Normal[float](
                loc=0 if zero_mean else np.random.uniform(-1, 1),
                cov=np.random.uniform(0, 1)**2
            )

        # Multivariate
        if isinstance(dim, int) and dim >= 1:
            loc = np.zeros(dim) if zero_mean else np.random.uniform(-1, 1, dim)
            L = np.random.uniform(0, 1, (dim, dim))
            return Normal[np.ndarray](loc, L @ L.T)

        raise ValueError(
            "The argument `dim` must be a positive integer (>0) or `None`."
        )

    # Properties
    @property
    def loc(self) -> T:
        return cast(T, self.__loc)

    @property
    def mean(self) -> T:
        return self.loc

    @property
    def mode(self) -> T:
        return self.loc

    @property
    def cov(self) -> T:
        return cast(T, self.__cov)

    # String representation
    def __repr__(self):
        return self.__str__()

    def __str__(self):
        return f"Normal(loc={self.loc}, cov={self.cov})"

    def latex(self, decimals: int = 2, max_dim: int = 3) -> str:
        """
        LaTeX representation `str` of the distribution.
        """
        if self.scalar:
            return r"$\mathcal{N}\big(" + f"{self.loc:.{decimals}f}, " + \
                   f"{self.cov:.{decimals}f}" + r"\big)$"

        loc = cast(np.ndarray, self.loc)
        cov = cast(np.ndarray, self.cov)

        if self.dim == 1:
            return r"$\mathcal{N}\big(" + f"{loc[0]:.{decimals}f}, " + \
                   f"{cov[0, 0]:.{decimals}f}" + r"\big)$"

        if self.dim > max_dim:
            return r"$\mathcal{N}\big(\text{" + f"{self.dim}-dimensional" + \
                   r"}\big)$"

        return r"$\mathcal{N}\left(" + \
               array_to_latex(loc, decimals=decimals)[1:-1] + ", " + \
               array_to_latex(cov, decimals=decimals)[1:-1] + r"\right)$"

    # Equality
    def __eq__(self, other: object) -> bool:
        """
        Check if two Normal distributions are equal.

        Inputs
        - other: `object` the other distribution to compare with.

        Returns
        `bool` whether the two distributions are equal.
        """
        if not isinstance(other, Normal):
            return False
        if self.scalar and not other.scalar or \
           not self.scalar and other.scalar:
            raise ValueError(
                "Cannot compare a scalar Normal distribution with a " +
                "multivariate Normal distribution."
            )
        return np.allclose(self.loc, other.loc) and \
               np.allclose(self.cov, other.cov)

    # To NDArray distribution
    def to_ndarray_distribution(self, *, ndarray_ok: bool = False) \
        -> Normal[np.ndarray]:
        """
        Convert the scalar distribution to a multivariate `Normal` distribution
        with NumPy arrays for `loc` and `cov`.

        Returns
        - normal: `Normal` multivariate distribution.
        """
        if not self.scalar and not ndarray_ok:
            raise ValueError(
                "The distribution is already a multivariate Normal " + \
                "distribution. No conversion needed. Set `ndarray_ok=True` " + \
                "to silence this error."
            )
        if not self.scalar:
            return cast(Normal[np.ndarray], self)

        return Normal[np.ndarray](
            loc=np.array([self.loc]), cov=np.array([[self.cov]])
        )

    # Wasserstein distance


    @staticmethod
    def _wasserstein_distance(mu: Distribution, nu: Distribution) -> float:
        """
        Compute the Wasserstein distance between two Normal distributions.

        Inputs
        - mu: `Normal` first distribution.
        - nu: `Normal` second distribution.

        Returns
        - distance: `float` Wasserstein distance between the two distributions.
        """


    # Import and export
    @classmethod
    @no_inheritance_classmethod
    def from_yaml(
            cls,
            filename: str | Path,
        ) -> Normal[NDArray]:
        """
        Create a multivariate `Normal` distribution from a YAML file.

        Arguments
        ---------
        filename: `str` or `Path`

        Returns
        --------
        normal: `Normal` multivariate distribution.
        """
        # Validate filename
        filename = Path(filename)
        if not filename.suffix == ".yaml":
            raise ValueError("The input file must have a `.yaml` extension.")

        # Load file
        yaml = YAML()
        with open(filename, "r") as f:
            data = yaml.load(f)

        # Build NumPy arrrays
        if "loc" not in data or "cov" not in data:
            raise ValueError(
                "The YAML file must contain 'loc' and 'cov' keys."
            )
        loc, cov = data["loc"], data["cov"]

        if isinstance(loc, list):
            loc = np.array(loc)
        if isinstance(cov, list):
            cov = np.array(cov)

        return Normal(loc, cov)

    @no_inheritance_method
    def export_yaml(
            self,
            filename: Path | str,
        ) -> None:
        """
        """
        # Validate filename
        filename = Path(filename)
        if not filename.suffix == ".yaml":
            raise ValueError("The output file must have a `.yaml` extension.")

        # Create a YAML object and a CommentedMap to store the data
        yaml = YAML()
        data = CommentedMap()

        if self.scalar:
            data["loc"] = self.loc
            data["cov"] = self.cov
            data.yaml_add_eol_comment("mean of the distribution", "loc")
            data.yaml_add_eol_comment("variance of the distribution", "cov")
        else:
            data["loc"] = cast(np.ndarray, self.loc).tolist()
            data["cov"] = cast(np.ndarray, self.cov).tolist()
            data.yaml_add_eol_comment("mean vector of the distribution", "loc")
            data.yaml_add_eol_comment(
                "covariance matrix of the distribution", "cov"
            )

        # Write to file
        with open(filename, "w") as file:
            yaml.dump(data, file)

        return

# Wasserstein distance registration
@Normal._register_wasserstein_distance(Normal)
def _(self: Distribution, other: Distribution) -> float:
    mu, nu = cast(Normal, self), cast(Normal, other)
    if not mu.dim == nu.dim:
        raise ValueError(
            "The input distributions must both be Normal distributions "
            "with matching dimension."
        )

    if mu.scalar and nu.scalar:
        dist = (mu.loc - nu.loc)**2 + (mu.std - nu.std)**2
        return np.sqrt(dist)

    dist = np.linalg.norm(mu.loc - nu.loc)**2
    sqrt_mu_cov = sqrtm(mu.cov)
    cov_term = np.real(sqrtm(sqrt_mu_cov @ nu.cov @ sqrt_mu_cov))
    dist += max(0, np.trace(mu.cov + nu.cov - 2 * cov_term))
    return np.sqrt(dist)

# Type aliases
MultivariateNormal = Normal[np.ndarray]
ScalarNormal = Normal[float]
